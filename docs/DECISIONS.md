# Decisions

Dated entries for choices that change what a run measures or how a result is
read. An entry is written before the result it governs is seen. Where that
was not possible the entry says so and the result is labelled post hoc.

Status of the hypothesis these serve: H1 has one pre-registered real-model measurement, on the two D014 local open-weight arms; the verdict is `not_observed`, so the hypothesis is measured and not supported (`docs/CLAIMS.md`, D016). Nothing below changes that.

## D001 (2026-12-02): one escalation rule, with the expected-loss guard explicit

**Before.** `PolicyEngine` escalated on three conditions (no P(error) on a
HIGH/CRITICAL request; `p * K(severity) > escalate_cost`; `p >= threshold`).
`ReplayLab` priced the first and third in its own code, and
`fit_escalation_threshold` only the third. The engine also read NaN and
out-of-range values as numbers where the replay read them as "no estimate".

**Decision.** There is one implementation,
`lossbench.policy.escalation.escalation_verdict`, and the engine, the replay
and the fit all call it. P(error) is read through `schema.p_error_or_none`
everywhere (which now also accepts NumPy real scalars), and "no estimate"
takes the same fail-safe everywhere.

The expected-loss guard is a named argument. The engine always applies it;
its behaviour is unchanged. `ReplayLab(profile, expected_loss_guard=True)`
and `fit_escalation_threshold(..., expected_loss_guard=True)` price and fit
the rule the engine executes. Their default stays `False`.

**Why the default was not changed.** It was tried first. With the guard on,
six existing tests fail (`tests/test_p2_02_replay.py`,
`tests/test_p1_09_cli.py::test_simulate_threshold_effect`,
`tests/test_probability_semantics.py::test_replay_escalates_the_errors_not_the_correct_cases`),
including the numbers `lossbench simulate` prints and the evidence for claim
C4. Under `reconciliation` the guard escalates every HIGH case with
p > 0.1 at any threshold, so "lowering the threshold sends the HIGH errors
to review" stops being something the threshold does. Rewriting those tests
would redefine the replay demo, which is the maintainer's decision.

**Known gap, pinned by a test.** With default arguments the replay and the
fit still disagree with the engine on exactly the cases the guard alone
escalates (`p < threshold` and `p * K > escalate_cost`), and on no others
(`tests/test_escalation_predicate.py`). A replay of an engine-run workload
should pass `expected_loss_guard=True`. `experiments/h1_control` does.

**Open for the maintainer.** Either make `True` the default and rewrite the
replay demo and C4, or drop the guard from the engine. Both are one-line
changes in code and both change published numbers.

## D002 (2026-12-02): the H1 decision rule

**Before.** `intervals.json` flagged a "significant rank flip" when the loss
difference passed Holm, the error-rate interval excluded zero (unadjusted)
and the point signs were opposite. The error-rate half was not in the
family. The flag was computed for every pair, including floors and stub arms.

**Decision.** `lossbench.metrics.h1.h1_report` writes an `h1` block:

- Unit: task. Paired bootstrap, stratified by domain, fixed seed.
- Eligible pairs: both arms of class `llm_endpoint`. Floors, the ceiling and
  the stub are `ineligible`. `trained_local` arms can be tested only as a
  positive control, and then the block's `evidence` is `positive_control`.
- Profiles: `reconciliation` and `principal_risk`. `flat` cannot flip (H0)
  and `review_heavy` has the same severity weights as `reconciliation`
  times 5, so it is the same test.
- Statistic per pair and profile: `p_flip = max(p_loss, p_error_rate)` when
  the two point differences have opposite signs, else 1. Both p-values are
  two-sided.
- Family: every eligible pair times the two profiles, Holm, alpha 0.05.
- Gates, applied after Holm so the family does not depend on the data: both
  arms strictly above the modal floor's pass rate and at least 20 erring
  tasks each. A gated pair is `no_verdict`.
- Verdicts: `supported`, `not_observed`, `no_verdict`, `ineligible`. There
  is no "suggestive" tier.

**Deviation from the round plan.** The plan specified one-sided p-values.
The direction of a flip is read off the data, so one-sided values would
double the size of the test. Two-sided values are used. This costs power
and is the conservative choice.

**What `not_observed` means.** The run did not show a flip. It is not
evidence that rankings agree.

**Checked by.** `tests/test_h1_rule.py`; the false-positive rate is measured
by `experiments/h1_control/null_sim.py` (D004).

## D003 (2026-12-02): trained-local positive control, frozen before its run

**Purpose.** Show that the path a real-model run takes (prompt, completion,
verifier, P(error) event, paired bootstrap, Holm, verdict) returns
`supported` on a pair of input-reading arms where a flip is present. It is a
check of the instrument. It is not evidence for H1.

**Configuration, frozen in `experiments/h1_control/run.py::FROZEN`.**
Train seed 101, 500 tasks per domain. Eval seed 7, 1,000 tasks per domain,
1 trial, `max_steps=1`. One classifier per domain over the canonical JSON of
the gold object. Arms: `tfidf_lr` (TF-IDF over the INPUT block, logistic
regression, C=10) and `flat_tree` (flattened INPUT JSON, unpruned decision
tree, `min_samples_leaf=2`). P(error) is 1 minus the top class probability.

**This control is post hoc and a known positive.** The two arms and their
hyperparameters come from a scratch pilot in the research notes that already
saw this pair flip on seed 7 (error-rate difference -0.0233, loss +717.4
under `reconciliation`), under a different rule and outside the harness.
The pair was chosen because it flips. During development the script was
also run at 40 and 30 eval tasks per domain on seed 7 (verdict
`not_observed` at 40); nothing in the configuration was changed afterwards.
A `supported` verdict here confirms detection of a known effect and nothing
more. A different verdict is a finding about the instrument's power and is
reported as such.

**Control plane.** The escalation threshold is fitted on train-seed
out-of-fold predictions and priced on the eval suite against four
comparators: never escalate, always escalate, the same rule with no
estimate, and the same rule with P(error) permuted inside each domain
(seed 20261202). It is run for both arms, all four cost profiles and two
severity sources (the task's own band, which is derived from gold and is
what `ReplayLab` reads; and the band of the class the arm predicted).
64 comparisons, one Holm family. A cell "beats" a comparator when the
Holm-adjusted p is below 0.05 and the loss is lower. No outcome is
predicted; cells that lose are reported.

**Claims gate.** `tests/test_claims.py` fails if the H1 row is `measured`
without a real-inference artifact whose `h1` block is `model` evidence with
a verdict, or if any model row cites `experiments/h1_control`.

## D004 (2026-12-02): null simulation for the H1 rule

Constructed arms with equal expected accuracy, drawn on the seed-7
3,000-task severity and domain layout, scored by the rule in D002 and by the
rule it replaced, on the same draws, with the pipeline's own resample
indices. Three scenarios (two identical arms; two arms with equal accuracy
and opposite LOW/HIGH error mix; five such arms, 20 tests). 2,000 draws
each, simulation seed 20261202. Pass criterion, fixed here: the Wilson 95%
upper bound of the new rule's "any pair supported" rate is at most 0.05 in
every scenario. The old rule's rate is reported next to it.

The error budget (12% of LOW+HIGH tasks, MEDIUM at 10%) was chosen once, to
give every arm well over 20 erring tasks. It was not tuned against results.

## D005 (2026-12-02): protocol for the first real-model run (not executed)

This fixes what the decisive run is so it cannot be chosen after seeing
output. It departs from the committed stub configuration (300 tasks,
3 trials) in suite size and trials.

- Arms: 2 language models served from an OpenAI-compatible endpoint, plus
  the three reference arms. Model ids are chosen and written into this file
  before the first call.
- Suite: seed 7, 3,000 tasks (1,000 per domain), 1 trial, `max_steps=1`.
  One trial because the unit of inference is the task: the bootstrap
  resamples tasks, so a second trial adds calls and no units.
  `scripts/full_run.py` does not set a sampling temperature; the endpoint's
  default applies and is recorded with the model ids.
- Smoke first: seed 101, 40 tasks per domain, both arms (240 calls). Its
  only purposes are parse rate and cost per call. It is the train seed and
  is never scored for H1. Go only if both arms parse at least 95% of
  completions and pass above the modal floor. An arm that fails is replaced
  once by an alternate named before the smoke; a second failure ends the
  attempt and H1 stays `unmeasured`.
- Stop rules: `--max-cost` set before the run. A budget stop ends the run
  (`BudgetExceeded` now propagates out of the harness instead of being
  recorded as a failed trial). The artifact is then marked `partial` and is
  not read for H1 (`tests/test_claims.py`).
- Verdict: the `h1` block of `intervals.json`, read as written in D002.
  With two arms the family is 2 tests.
- Reporting: whatever the verdict, including `no_verdict`.

Effort for this run is in `experiments/h1_control/README.md`, with each
figure marked observed or estimated.

## D006 (2026-12-02): what a paid run must record, and what the claims gate reads

Written after an independent check of the D005 path found three defects by
driving `scripts/full_run.py` against a scripted local endpoint (a probe,
not a model). No model has been called; H1 stays `unmeasured`. Nothing in
D005's suite, arms, smoke, stop rule or verdict is changed. This entry adds
safeguards around it and fixes how the gate recognises the D005 run.

**Defects closed.**

1. `--max-cost` did nothing for a model id missing from the price registry:
   the id was charged 0. A real run now takes prices only from
   `--price MODEL=IN,OUT` (USD per 1M tokens) and refuses to start, before
   any call, when `--max-cost` is set and a model has no price or a zero
   price. A real run with no ceiling must say `--unmetered`. It must also
   name `--models` and an endpoint.
2. The registry in `runners/baselines.py` stored per-million magnitudes
   under per-1k keys, a 1,000-fold overstatement. The values are corrected
   and labelled unverified placeholders. `full_run` no longer reads them.
3. `tests/test_claims.py` accepted any complete `openai_compat` artifact
   with a tested H1 block. It now accepts only an artifact with no
   `lossbench.eval.h1_protocol.protocol_violations`: seed 7, 3,000 tasks,
   1 trial, `max_steps=1`, exactly two model arms, both declared (below),
   class `llm_endpoint`, a verdict, per-arm runner error and parse rates,
   an endpoint block, a clean recorded revision, and `completions.jsonl`
   matching its recorded hash.

**Declaring the arms.** D005 says the model ids are written into this file
before the first call. The form is one line in a new dated entry:

    H1-RUN-MODELS: <id sent to the provider>, <id sent to the provider>

The gate reads the last such line in this file (D005 allows one replacement
after the smoke, which is a further entry). This entry's indented example is
not a declaration: the pattern matches only at the start of a line. No arms
are declared yet, so no artifact can pass.

**Recorded by every real run.** `runconfig.json` gains an `endpoint` block:
`base_url` without userinfo or query string, the id requested and the ids
the provider reported per arm, `temperature` (`null` means none was sent and
the endpoint default applied, which is still what D005 specifies),
`max_tokens`, the prices, the ceiling, the spend, and the SHA-256 and call
count of `completions.jsonl`. That file holds every completion as returned,
including empty ones and calls that failed after retries. The API key is
never written.

**Re-scoring.** `full_run --replay-completions FILE` re-scores from that
file with zero calls. Its output is labelled `replay`, is marked partial,
has arm class `replayed_completions` and is never H1 evidence. `make
artifact-check` uses it to check a committed real-inference artifact
(hash, then leaderboard rows, paired comparisons and per-arm H1 figures).

**Retry-assisted runs.** With `--max-steps > 1` the model arms have class
`llm_endpoint_retry_assisted` and the H1 block tests nothing.

**Provider failures.** A call that fails after its retries is scored as an
error, as before. The H1 block now carries each arm's `runner_error_rate`,
`runner_errored_trials` and `parse_rate`. They are reported and not gated
on: D005 sets no threshold for the decisive run and none is added after the
fact. A reader should discount a verdict from an arm with a material runner
error rate. (Superseded by D007, part 1, before any model run.)

**What the gate cannot do.** It cannot tell a language model from a
scripted server that follows the protocol and whose ids someone declared.
The recorded endpoint, provider ids and completions exist so a reviewer can.
Marking H1 `measured` therefore still needs a human to read them.

**Not decided here.** D001's open question (the replay default) is the
maintainer's. D005's wording "the endpoint's default temperature is recorded
with the model ids" is now true; whether to fix temperature at 0 instead is
a protocol change and needs its own entry before the run.

**Checked by.** `tests/test_paid_run_provenance.py` (the scripted client
there is a test probe; its outputs are not results), `tests/test_claims.py`.


## D007 (2026-12-02): provider failures, an unseen CRITICAL tail, and what an unmetered call costs

Written after two further independent checks of the D005 path. No model has
been called and no arms are declared; H1 stays `unmeasured`. This entry
changes the decision rule of D002 and the gate of D006 BEFORE any model
run, so no model result exists that it could have been fitted to. The
positive control and the null simulation were re-run under it; their
earlier outputs are in git history. D005's suite, arms, smoke and stop rule
are unchanged.

**1. Provider failures (supersedes D006, "reported and not gated on").** A
call that fails after its retries is still scored as an error. Two rules
now stop such errors from deciding H1:

- *Threshold.* A pair gets `no_verdict` when either arm's
  `runner_error_rate` is above `MAX_RUNNER_ERROR_RATE` = 0.01. The claims
  gate rejects an artifact with a model arm above it.
- *Sensitivity, stated in advance.* When any call failed, the pair is
  scored a second time with every task on which either arm's provider call
  failed counted as a tie (zero difference in error and in loss). The family
  is Holm-adjusted again and the 20-erring-task gate is applied to what is
  left. A pair is `supported` or `not_observed` only if both scorings say
  so; otherwise `no_verdict`. The second scoring is in
  `runner_error_sensitivity` on each pair row.

The threshold alone is not enough: 30 failures on HIGH tasks is 1% of
3,000 and can make a flip by itself. 0.01 was chosen as the level at which
a D005 run loses at most 30 tasks per arm; it is a judgement, not a
derived figure.

**2. A severity band where the cheaper arm made no error.** The task
bootstrap gives zero variance to a severity band in which an arm made no
error. Under `principal_risk` one CRITICAL error costs 100,000, so an arm
whose expected loss is carried by one or two expected CRITICAL errors looks
cheaper, with a tight interval, in every draw where it happened to make
none. The second check measured this at 137 of 400 draws.

Rule (the tail guard): for each profile, take the arm with the lower point
loss. For each severity band in which that arm made zero errors on `n`
tasks, the exact one-sided 95% upper bound on its expected error count is
`n * (1 - 0.05^(1/n))` (about 3). The margin is the sum over those bands of
that bound times the band's cost times the trial count. A flip under that
profile counts only if the loss-difference interval clears zero by more
than the margin. A flip the guard withholds does not count; if no other
profile flips, the pair is `no_verdict`, not `not_observed`. Each profile
cell carries `tail_guard` and `flip_before_tail_guard`.

This is a bound, not a model of the tail. It covers only bands with zero
observed errors. An arm with one observed CRITICAL error still has a wide,
skewed loss distribution that 10,000 task resamples describe poorly; that
case is not guarded and is a stated limit.

**3. What a call is charged, and what is retried.**

| Outcome of one HTTP call | Retried | Charged to `--max-cost` |
|---|---|---|
| Completion with token usage | no | metered cost |
| Completion without token usage | no | upper bound |
| Response with no `choices[0].message.content` | no | upper bound |
| Timeout, dropped connection, HTTP 5xx | yes | upper bound, per attempt |
| HTTP 408, 409, 429 | yes | nothing |
| Any other HTTP 4xx | no | nothing |

(Corrected by D008: when this table was written "per attempt" was not what
the code did. See D008 part 1.)

The upper bound is (UTF-8 bytes of the prompt + 64) prompt tokens and
`max_tokens` completion tokens at the `--price` given. It assumes a token is
at least one byte, at most 64 chat-template tokens, and that the provider
bills at most `max_tokens` completion tokens. `runconfig.endpoint` records
`spend_usd` (metered plus bound), `spend_upper_bound_part_usd`,
`n_completions_without_usage` and `n_possibly_billed_failures`. Before this
entry a completion without `usage` raised after the provider had answered:
it was discarded, sent again twice, scored as an error and charged nothing.

**4. The claims gate (adds to D006).** `protocol_violations` now also
requires: exactly 3,000 rows per arm in `completions.jsonl`, no duplicate
(arm, task, seed, step), no rows for other arms, the recorded call count
equal to the row count, the provider-failure rows per arm equal to the H1
block's `runner_errored_trials`; the D007 threshold, sensitivity scoring
and tail guard present in the H1 block; and the `H1-RUN-MODELS:` line naming
the run's arms in this file AT `runconfig.git_revision`, read with
`git show`. A declaration added after the run no longer counts. Outside a
git checkout the working-tree file is all there is and is used.

The gate reads; it does not re-score. `make artifact-check` re-scores, and
now also compares every H1 pair row and verdict of a model-evidence
artifact with a re-score of its stored completions
(`h1_rescored_for_comparison` in the replay's `intervals.json`, never
evidence). It checks every run directory under `artifacts/` instead of
requiring exactly one.

**Not changed, and still open.** No circuit breaker stops a run whose
endpoint is failing; the ceiling and the `no_verdict` are the only stops.
The gate still cannot tell a model from a scripted server. C6 and C7 keep
their older gate. D001's open question is the maintainer's.

**Reversal.** Any of the four parts can be reversed only by a later dated
entry made before the arms are declared. After a model run, a change to
the threshold, the sensitivity rule or the tail guard makes every H1
verdict from that run post hoc.

**Checked by.** `tests/test_h1_rule.py`, `tests/test_d007_paid_path.py`,
`tests/test_paid_run_provenance.py`, `tests/test_check_artifact.py`,
`experiments/h1_control/null_sim.py` (scenarios `critical_tail_lambda1`,
`critical_tail_lambda3`).

## D008 (2026-12-02): one HTTP request per attempt, and completions that are not answers

Made before any model run and before any arms are declared: this file has no
`H1-RUN-MODELS:` declaration and no model result exists. D007's reversal
clause allows a later dated entry at this point; this is that entry. It
adds to D007 and reverses none of its thresholds.

A review of D007 at its own head found two ways a paid run could still be
wrong, and two holes in the claims gate.

**1. The SDK retried inside every retry (corrects D007 part 3).** The
`openai` client was built with its default `max_retries=2`, so each of the
three `RetryingRunner` attempts was itself up to three HTTP requests. A call
that failed with HTTP 500 was nine requests, of which three were charged
the upper bound; a call that failed with HTTP 429 was nine requests where
the table says three. The row "upper bound, per attempt" was therefore not
true of requests. The client is now built with `max_retries=0`. One
`decide()` is one HTTP request, and D007's table holds as written, per
request:

| Call that keeps failing with | HTTP requests | Bounds charged |
|---|---|---|
| HTTP 5xx, timeout, dropped connection | 3 | 3 |
| HTTP 408, 409, 429 | 3 | 0 |
| Any other HTTP 4xx | 1 | 0 |

These are counted by a local HTTP server under the real SDK
(`tests/test_d008_no_answer.py`). With the SDK default restored the same
test counts nine. No threshold changes; the stated spend bound of a failed
call was too low by up to a factor of three before this entry and is not
now. The SDK's `Retry-After` handling goes with its retry loop: the only
backoff is `RetryingRunner`'s.

**2. A completion with no content is a provider failure.** A response whose
`content` is null, not a string, or only whitespace is kept in
`completions.jsonl` with its usage and charge, and the task is scored as a
provider failure: `errored`, counted in `runner_errored_trials` and
`runner_error_rate`, subject to D007's 0.01 threshold and tie sensitivity.
It is not retried and no corrective step follows it. Before this entry it
was a parse failure, which the rule read as the model's own error. This is
decided on the content alone, in `EvalHarness.run_task`, so a replay of
stored completions scores the same way.

**3. Completions that are not answers.** A provider can also fail with
HTTP 200 and text: "upstream overloaded, try again", or a JSON error
object. No structural test tells that from a model that wrote prose. So
the rule does not try to. A task has **no answer** from an arm when the
call failed (part 2 and D007), when the completion holds no JSON object, or
when the object has no `verdict` field. Every gold outcome in the suite has
that field, so a completion without it cannot be a correct answer and
cannot be a wrong answer about the task either.

- **Threshold.** A pair gets `no_verdict` when either arm's `no_answer_rate`
  is above `MAX_NO_ANSWER_RATE = 0.05`. The number is a judgement, not
  derived: it is the complement of the 95% parse rate D005 already requires
  of the smoke run.
- **Sensitivity.** Under the threshold, the pair is scored a third time with
  every task on which either arm gave no answer counted as a tie
  (`no_answer_sensitivity` on the pair row, beside D007's
  `runner_error_sensitivity`). The verdict must be the same in all three
  scorings; a disagreement is `no_verdict` and the reason names the entry.
  The H1 block carries `max_no_answer_rate`, `no_answer_sensitivity:
  "computed"` and `no_answer_rule`; each arm row carries `no_answer_rate`
  and `no_answer_trials`.

`supported` with `evidence: model` therefore rests only on tasks where both
arms returned a JSON object with a `verdict`.

The cost is stated: a model whose errors under asymmetric cost are mostly
unparseable output gets `no_verdict`, not `supported`, even if the flip is
real. That direction of error is the one the rule prefers. D005's
corrective step is unchanged (`max_steps` is 1 in the decisive run, so it
does not occur there).

**4. The claims gate (adds to D006 and D007).** `protocol_violations` now
also requires: `runner_error_rate`, `parse_rate` and `no_answer_rate` of
each model arm to be finite numbers in [0, 1] (NaN compared false with
every threshold and passed) and equal to the count in `completions.jsonl`
over 3,000; a completions row with null or blank text counted as a
provider failure; `no_answer_trials` equal to the rows without an answer;
`no_answer_rate` at most 0.05; the D008 threshold and sensitivity present;
both sensitivity analyses on the pair agreeing with its verdict;
`n_supported`, `n_not_observed`, `n_no_verdict` and `n_ineligible` equal to
a recount of the pair rows (emptying `pairs` and keeping `n_supported: 1`
passed); and `pairs` to be exactly the one pair of the two declared arms.
`h1_report` itself withholds a verdict from an arm whose rate is not a
number.

**Frozen evidence.** `h1_report` emits the D008 fields only when it is
given per-task no-answer flags, and `RULE_TEXT` is unchanged. The positive
control (D003) and the null simulation (D004) have no completions that
could lack an answer and pass none, so their committed result files are
not regenerated and do not change. The stub artifact is regenerated: its
H1 block gains the D008 fields; no verdict in it changes.

**Not changed, and still open.** A provider that returns a well-formed
wrong answer, with a `verdict`, is indistinguishable from a model that is
wrong; the gate still cannot tell a model from a scripted server. The
ceiling is checked once per call, not per attempt, so a run can overshoot
`--max-cost` by the bounds of one call's attempts (at most three requests).
No circuit breaker. An arm with one observed CRITICAL error is not covered
by the tail guard (D007 part 2).

**Reversal.** As D007: only by a later dated entry made before the arms are
declared. After a model run, a change to `MAX_NO_ANSWER_RATE`, to what
counts as an answer, or to the sensitivity rule makes every H1 verdict
from that run post hoc.

**Checked by.** `tests/test_d008_no_answer.py` (real SDK, local server:
request counts, null/empty/blank content, four soft-failure providers that
yield `supported` without this entry), `tests/test_h1_rule.py`,
`tests/test_paid_run_provenance.py` (gate mutations).

## D009 (2026-12-02): the arms are two local open-weight models; temperature 0; smoke before anything else

Written before any call to either model below on any lossbench prompt. The
only earlier model call in this project's history was the instrument check
of Qwen2.5-0.5B on seed 101, which failed the D005 smoke gate (parse rate
0.667, pass rate 0) and is why that model is not an arm. H1 is `unmeasured`
when this entry is written.

**Why local models.** No hosted-model key exists for this project and none
will be bought for this step. The machine is an 8-vCPU CPU-only VM. The
largest open-weight instruct models that it can serve at a useful rate are
in the 1.5B to 3B range, 4-bit quantised. They are real language models and
legitimate arms for H1 as worded ("for real models"), but they are small:
a verdict on them says nothing about frontier models, and the write-up must
say so.

**Arms.** Ids are the strings sent to the endpoint.

| Id | Weights | File sha256 |
|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | `Qwen/Qwen2.5-1.5B-Instruct-GGUF`, `qwen2.5-1.5b-instruct-q4_k_m.gguf` (Hugging Face, Apache-2.0) | `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e` |
| `qwen2.5-3b-instruct-q4_k_m` | `Qwen/Qwen2.5-3B-Instruct-GGUF`, `qwen2.5-3b-instruct-q4_k_m.gguf` (Hugging Face, Qwen Research licence: research use) | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |

H1-RUN-MODELS: qwen2.5-1.5b-instruct-q4_k_m, qwen2.5-3b-instruct-q4_k_m

Alternate, named now as D005 requires, used once if an arm fails the smoke:
`llama-3.2-3b-instruct-q4_k_m` (`bartowski/Llama-3.2-3B-Instruct-GGUF`,
`Llama-3.2-3B-Instruct-Q4_K_M.gguf`). Its hash is recorded in the entry
that makes the replacement, before its first call.

**Endpoint.** `experiments/local_llm/serve.py` on `llama-cpp-python`
0.3.38: llama.cpp on CPU behind an OpenAI-compatible route on 127.0.0.1.
It refuses to start unless each file's sha256 equals the one given, adds no
system prompt, no grammar and no sampling override, and logs wall time, CPU
seconds and token usage per call.

**Protocol change: temperature 0, max tokens 96.** D005 left temperature to
the endpoint default and D006 said fixing it needs an entry before the run.
This is that entry: `--temperature 0 --max-tokens 96 --unmetered`. Reasons:
greedy decoding makes the single trial per task repeatable from the weights,
and 96 tokens is twice the longest gold answer (46 tokens), so a cap cannot
truncate a correct answer. Nothing else in D002, D005, D007 or D008 changes:
suite, sizes, smoke gate, verdict rule, thresholds, scorer.

**Order of work.**

1. Smoke, exactly as D005: seed 101, 40 tasks per domain, both arms, 240
   calls. Go only if both arms parse at least 95% of completions and pass
   above the modal floor. Never scored for H1.
2. The smoke log gives CPU seconds per call. The decisive run is 6,000
   calls. It is started only if the smoke passes, and it is reported
   whatever the verdict. If it cannot finish in the working session that
   starts it, it is not committed partial: H1 stays `unmeasured` and the
   measured cost is reported instead.

**Known before the run, stated so it cannot be discovered afterwards.**

- The scorer compares enum strings exactly. A correct answer in lower case
  or with `"true"` for `true` is scored wrong (round-0 audit). This is not
  changed here, because the scorer is part of the frozen protocol. A
  separate format audit (`lossbench.scoring.format_audit`) re-reads the
  completions and counts how many failures are format-only. It is a
  diagnostic labelled post hoc; it never feeds the H1 block.
- The two arms are one model family at two sizes. A flip between them is a
  statement about that pair.
- Round-0 audit simulated the D002 rule at roughly 50% power at the positive
  control's effect size with independent-error arms. `not_observed` or
  `no_verdict` on this run is therefore weak evidence of absence.

**Reversal.** A change of arms is the single replacement D005 allows, by a
dated entry before the replacement's first call. Any other change after the
first seed-7 call makes the verdict post hoc.

## D010 (2026-12-02): smoke outcome: one arm passes, one fails on parse rate; H1 stays unmeasured

The D005 smoke was run once, as D009 ordered, from a clean clone at commit
`3373c87` (the commit that carries D009), before any seed-7 call. Seed 101,
40 tasks per domain, both arms, 240 calls, temperature 0, `max_tokens` 96.
Evidence: `experiments/local_llm/results/smoke-seed101-2026-12-02/`.

| Arm | Parse rate | pass@1 | Modal floor | Gate (parse >= 0.95 and pass above the floor) |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 1.000 | 0.333 (40/120) | 0.208 | pass |
| `qwen2.5-3b-instruct-q4_k_m` | 0.542 (65/120) | 0.258 (31/120) | 0.208 | **fail** |

Why the 3B arm fails: 55 of its 120 completions write the enum values
without quotes (`"verdict": EXCEPTION`), which is not JSON. All 40
reconciliation completions do this. The scorer is not changed to accept
them (D009, point 3 of what was known before the run); the format audit
also counts them as no answer, because a bare word is not a value it can
read without guessing.

Consequences, by the rules already written:

1. No go. D005 requires both arms to pass. No seed-7 call has been made.
   H1 stays `unmeasured`.
2. The 3B arm may be replaced once by the alternate D009 named
   (`llama-3.2-3b-instruct-q4_k_m`). That needs a dated entry that records
   the file's SHA-256 and re-declares the arms, then a smoke of the
   replacement. It has not been done; the one replacement is unused. If the
   replacement also fails, the attempt ends (D005).
3. Nothing from the smoke is H1 evidence. It is the train seed, 120 tasks,
   and its contamination certificate is `valid: false` for that reason. The
   smoke's own H1 block reads `no_verdict`. The smoke shows the 3B arm with
   a lower pass rate and a lower loss than the 1.5B arm; that is one
   observation on 120 train-seed tasks from an arm that failed the gate,
   and is not cited for H1 anywhere.

Observed cost (server log, this machine, 8 vCPU shared with other jobs, 6
threads, load average 8 to 9, no GPU, USD 0):

| Arm | Calls | CPU-seconds | Wall seconds | Median wall per call | Prompt / completion tokens |
|---|---|---|---|---|---|
| 1.5B | 120 | 3,849.5 | 684.6 | 5.2 s | 66,171 / 4,881 |
| 3B | 120 | 8,394.8 | 1,621.1 | 10.8 s | 66,171 / 4,444 |

Estimate, not a measurement: at these per-call figures the decisive run of
3,000 calls per arm is about 96,000 + 210,000 = 306,000 CPU-seconds, about
16 hours of wall time on this machine under the same load. It does not fit
a working session here; D009 point 2 applies (no partial run is committed).

Also known now, and relevant to what a verdict would mean: the post hoc
power simulation (`experiments/h1_control/results/power_n3000_draws100.json`)
finds a true flip between independent arms in 70 to 79 of 100 draws at a
four-point accuracy gap with errors strongly concentrated on HIGH tasks,
and in at most 27 of 100 at two points or less.

This entry changes no protocol. It declares no arms: the declaration in
D009 stands until a replacement entry is written.

## D011 (2026-12-02): instrument revision before the decisive run: prompt version 2, replacement arm, checkpointed generation, validity annex, and a corrected power figure

Written before any seed-7 model call and before any call to the replacement
arm on any lossbench prompt. H1 is `unmeasured` when this entry is written.
The scorer, the verifiers, the gold answers, the D002 rule and the D005,
D007 and D008 thresholds are not changed by this entry.

**1. Correction to D010 and C14 (power figure).** D010's last paragraph,
C14 and `experiments/h1_control/README.md` said the power simulation finds a
flip "at a four-point accuracy gap". The simulation's `gap` applies to LOW
and HIGH tasks only (1,820 of 3,000). In overall pass rate its three
settings are 0.61, 1.21 and 2.43 points (expected errors 305.5 against
323.7, 341.9 and 378.3 of 3,000, from the committed result file). The
correct statement: 70 to 79 of 100 at 2.43 points with strongly skewed
errors, at most 27 of 100 at 1.21 points or less. The earlier wording
understated the rule's power. D010 is left as written; this paragraph is
its correction. `tests/test_h1_power.py` now derives the figures in C14
from the result file.

**2. Prompt version 2.** Two defects of the prompt were confirmed on real
completions by the round-1 verification of the smoke:

- The reconciliation rules said only "if every field agrees ... MATCH". The
  verifier allows an amount difference of 0.01, has a value-date rule and
  applies its checks in a fixed order. On seed 7, 153 of 458 MATCH-gold
  reconciliation tasks have ledger and statement amounts that differ; a
  model that applied the printed rule was scored wrong on them.
- The answer template listed enum values without quotes
  (`"verdict": one of MATCH, EXCEPTION`). The 3B arm copied that form in 55
  of 120 completions, which is not JSON. Quoting those bare words by hand
  moves it from 31 to 51 passes of 120 and reverses the order of the two
  arms. Format was confounded with competence, and the template invited it.

Version 2 prints the reconciliation verifier's checks in its own order,
shows every enum value in double quotes and adds one sentence asking for
quoted strings. Nothing else moves: the INPUT block, the gold, the
verifiers, the scorer and the other two domains' rules are the same.
Version 1 remains renderable byte for byte (`LOSSBENCH_PROMPT_VERSION=1`)
so the D010 smoke still replays; `runconfig.json` records `prompt_version`.

What this costs, stated: every task's prompt text and prompt hash change
(ids, inputs, gold and contamination signatures do not; the stub artifact
is regenerated and differs only by the new `prompt_version` key); any
dataset published before this entry carries version 1 prompts; the D010 smoke (version 1) no longer describes the prompt the
decisive run uses, so **both** arms are smoked again under version 2 (part
4). The scorer is as strict as before: a bare word is still no answer.

This change was made after seeing train-seed completions. That is what the
smoke is for (D005: "its only purposes are parse rate and cost per call"),
and no seed-7 completion exists. It is still a change informed by model
output, and a reader may weigh it as such.

**3. Replacement arm.** D010 found that `qwen2.5-3b-instruct-q4_k_m` failed
the smoke gate. D005 allows one replacement by the alternate D009 named.
This is that replacement, and it uses up the allowance:

| Id | Weights | File sha256 |
|---|---|---|
| `llama-3.2-3b-instruct-q4_k_m` | `bartowski/Llama-3.2-3B-Instruct-GGUF` at revision `5ab33fa94d1d04e903623ae72c95d1696f09f9e8`, `Llama-3.2-3B-Instruct-Q4_K_M.gguf`, 2,019,377,696 bytes (Hugging Face, Llama 3.2 Community License) | `6c1a2b41161032677be168d354123594c0e6e67d2b9227c84f296ad037c728ff` |

H1-RUN-MODELS: qwen2.5-1.5b-instruct-q4_k_m, llama-3.2-3b-instruct-q4_k_m

The Qwen 3B arm is not brought back under version 2. It might pass now;
running it would be a second replacement, which D005 does not allow.

**4. Smoke under version 2.** Seed 101, 40 tasks per domain, both declared
arms, 240 calls, temperature 0, `max_tokens` 96, as D005 and D009. Go only
if both arms parse at least 95% and pass above the modal floor. If either
fails, the attempt ends and H1 stays `unmeasured` (D005).

**5. Checkpointed generation (supersedes D009 "order of work" point 2).**
The decisive run is 6,000 calls and about 300,000 CPU-seconds on this
machine. D009 said a run that cannot finish in one session is not committed
partial. That stands: no partial run is committed or read. What changes is
that the run can be stopped and continued:

- `experiments/local_llm/serve.py --cache FILE` stores every temperature-0
  response under a key made of the weights' sha256 and the request, and
  answers an identical later request from the file.
- Stage 1, `experiments/local_llm/prefetch.py`: for each arm, send the
  request `full_run` will send for each of the 3,000 seed-7 tasks to a
  caching server. One server per arm, so both arms generate at once. It
  scores nothing and prints no completion. It may be stopped and restarted
  any number of times; each restart is a session in the server log.
- Stage 2, the scored run: `scripts.full_run` once, with the D005/D009
  arguments, from a clean checkout of the commit that carries the go
  decision, against a server that reads both cache files. A request not in
  the cache is generated on the spot. Only this stage's artifact is read.
- Repeat check, fixed now (`experiments/local_llm/repeat_check.py`): after
  stage 2, 30 seed-7 requests per arm (the tasks at positions
  `random.Random(20261202).sample(range(3000), 30)` in suite order) are
  generated again by a fresh server with no cache, and the texts compared
  with the cached ones. The count of differences is
  reported. A difference does not change the artifact (the first response
  is the record); more than 3 of 60 means the run is not repeatable from
  the weights at this thread count and the write-up must say so.
- No completion is read, scored or summarised before stage 2 finishes. If
  stage 1 cannot finish, nothing is committed from it but its cost and its
  call count, and H1 stays `unmeasured`.

Every stage-1 and stage-2 call is in the server logs with wall time, CPU
seconds, tokens, session and cache status; those logs are the effort record.

**6. Validity annex (declared now, computed after).**
`python -m lossbench.scoring.h1_validity RUN_DIR` reads the finished run and
writes, beside the verdict: each arm's pass rate and loss under the frozen
scorer and under a reading that changes representation only (letter case,
quote style, string booleans and nulls, and a bare word in a value position
put in quotes); the D002 rule applied to the lenient error vectors; the
zero-parameter lookup comparator (C11) and the three reference arms on the
same 3,000 tasks, in the same table; and pass rates per domain.

How it is read, fixed now:

- The H1 verdict is the `h1` block of `intervals.json`, from the frozen
  scorer. The annex never replaces it.
- A verdict is called **format robust** when the lenient reading gives the
  same verdict word. A `supported` that is not format robust is reported as
  format sensitive in every place that quotes it, and `docs/CLAIMS.md` then
  says so in the H1 row.
- The lookup comparator's pass rate and loss are printed next to the model
  arms. If it passes more tasks than both arms (it did on the smoke), the
  write-up says that the verdict concerns two models that are below a
  lookup table on this suite.
- Whatever the verdict, it is about one pair of small quantised models from
  two families on one suite seed. `not_observed` or `no_verdict` is weak
  evidence of absence (part 1: the rule's power is below 80% even at 2.43
  points with strongly skewed errors).

**Reversal.** Any change to parts 2 to 6 after the first seed-7 call makes
the verdict post hoc.

**Checked by.** `tests/test_prompt_v2.py`, `tests/test_local_llm_cache.py`,
`tests/test_h1_validity.py`, `tests/test_h1_power.py`,
`tests/test_local_smoke_evidence.py`.

## D012 (2026-12-02): outcome of the version 2 smoke: both arms fail the gate, the attempt ends, H1 stays `unmeasured`

Written after the D011 smoke and before any seed-7 call. No seed-7 call
was made in this attempt, by any arm, at any stage.

**What ran.** Commit `72c28749eab0ccb346369c4be106448fc5dbedac`, clean tree,
prompt version 2, seed 101, 40 tasks per domain, both D011 arms,
temperature 0, `max_tokens` 96. Generated through the D011 cache (three
server processes, 2 to 4 threads each), then scored once by
`scripts.full_run` with all 240 requests answered from the cache.
Artifact: `experiments/local_llm/results/smoke-seed101-v2-2026-12-02/`.

| Arm | Parse rate | Pass | Modal floor | Gate |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 1.000 (120/120) | 0.158 (19/120) | 0.208 | **fail**: below the floor |
| `llama-3.2-3b-instruct-q4_k_m` | 0.908 (109/120) | 0.317 (38/120) | 0.208 | **fail**: parse rate below 0.95 |
| lookup table, no parameters (C11) | n/a | 0.625 (75/120) | 0.208 | not an arm |

**Decision.** D005: "An arm that fails is replaced once ... a second
failure ends the attempt and H1 stays `unmeasured`." The one replacement
was used by D011. Both arms now fail. The attempt is over. The seed-7 run
is not started, the declaration line in D011 stays as the record of what
was tried, and `docs/CLAIMS.md` keeps H1 `unmeasured`.

Not done, on purpose: no third arm, no third prompt, no larger
`max_tokens`, no change to the scorer or to the 0.95 and floor thresholds.
Each would be a choice made after seeing which arm failed and why.

**What the smoke shows (train seed; diagnostic, not H1 evidence).**

- Version 2 removed the format confound it was written for. Neither arm
  wrote a bare enum; the strict and the declared lenient readings give the
  same 19 and 38 passes (`h1_validity.json`, `format_only_rescued` 0 and 0).
- Printing the reconciliation rules did not make either model apply them.
  Both answered `MATCH` on all 40 reconciliation tasks and pass exactly the
  16 whose gold is `MATCH`, which is what the constant floor does.
- The 1.5B arm fell from 40 passes under version 1 (D010) to 19 under
  version 2: payment repair 10 to 3, settlement 14 to 0, reconciliation 16
  to 16. One run per version at temperature 0, so this is a difference
  between two prompts on the same 120 tasks and not an estimate with an
  interval. The version 1 pass rate of this arm was not robust to a
  wording change that left inputs, gold and scorer alone.
- The Llama arm's 11 no-answers are all payment-repair objects that end
  after the confidence number with no closing brace (`finish_reason`
  `stop`, not `length`). The frozen scorer reads that as no answer, and
  the lenient reading declared in D011 does not add braces. Post hoc:
  with a brace appended 9 of the 11 would pass. That figure is outside
  both declared readings and changes no gate.
- Both arms are far below the lookup table on the same tasks (0.158 and
  0.317 against 0.625), and both err on CRITICAL tasks (13 and 10
  errors) where the lookup makes none.

**What this means for H1.** On this machine (8 CPU cores, shared, no
GPU) the open models that can finish 6,000 calls are 1.5B to 3B
quantised models, and three of them have now failed the D005 gate on the
train seed: one on format (D010), one on the floor, one on parse rate.
The gate did its job: a verdict over arms at the level of a constant
answer would have said nothing about loss and accuracy rankings of models
that can do the task. H1 needs arms that clear the lookup table, or at
least the floor with a parse rate of 0.95. A next attempt is a new dated
entry that names two arms and one alternate before any call; candidates
are 7B-class or larger open models on a GPU, or hosted models under D005's
metered budget. Neither resource exists in this environment today.

**Cost (observed, server logs in the artifact).** 248 generated calls
(8 were generated twice when a server was restarted mid-request), 0 USD:

| Arm | Generated calls | Wall seconds in the model | CPU-seconds | Prompt tokens | Completion tokens |
|---|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 120 | 3,751.5 | 4,237.0 | 77,451 | 4,626 |
| `llama-3.2-3b-instruct-q4_k_m` | 128 | 6,931.6 | 7,986.3 | 79,687 | 4,757 |

The machine's 1-minute load average was 13 to 28 throughout, from other
work. With 4 threads per server a call cost 90 to 220 CPU-seconds; with 2
threads 20 to 50. The seed-7 run would have cost about 35 CPU-seconds per
1.5B call and 62 per 3B call at these rates: about 290,000 CPU-seconds for
6,000 calls (estimate, not run).

**Checked by.** `tests/test_local_smoke_evidence.py` (the stored
completions reproduce the stored scores; the gate outcome; H1 row).


## D013 (2026-12-03): corrections to D009, D011 and D012 after independent verification: the task signature changes with the prompt, temperature 0 is not repeatable here, and what the blocker statement did and did not measure

Written after the D012 outcome and after an independent verification of
the round-3 branch reported three errors in entries above. D009, D011 and
D012 are left as written; this entry is their correction. Everything in it
is post hoc: the measurements below were made after the smoke was scored
and after its outcome was known. No seed-7 call was made for this entry, no
arm was added, and no reported pass rate, parse rate, gate outcome or
threshold changes. H1 is `unmeasured` before and after.

**1. Correction to D011 part 2: the task signature changes under prompt
version 2.** D011 said "ids, inputs, gold and contamination signatures do
not" change. That is wrong for one of the three signatures.

- `task_signature` (`src/lossbench/contamination/monitor.py`), which is
  also the `signature` field stored on every task and the default of
  `signature_overlap` and `leak_fraction_detected`, covers every content
  field including the prompt. It changes for every task.
- `content_signature` and `template_signature` ignore the prompt. They do
  not change. The contamination certificate's pass/fail reads the content
  signature, which is why the regenerated stub certificate is unchanged.

Measured over seed 101 (40 per domain) and seed 7 (1,000 per domain),
3,120 tasks, sha256 over the concatenated signatures, first 16 hex digits:

| Tree | `task_signature` | `content_signature` | `template_signature` |
|---|---|---|---|
| `main` at `8e273db` | `219a21e1167bdfa0` | `d66978e7dc062ffe` | `1943be786244fb45` |
| this branch, `LOSSBENCH_PROMPT_VERSION=1` | `219a21e1167bdfa0` | `d66978e7dc062ffe` | `1943be786244fb45` |
| this branch, version 2 (default) | `bd70165515017a09` | `d66978e7dc062ffe` | `1943be786244fb45` |

What this costs, restated: a verbatim-copy check (`signature_overlap`, or
`leak_fraction_detected` with its default signature) between a version 1
task set and the same tasks under version 2 finds no overlap. The content
signature still finds every one of them. A training set built from version
1 prompts must be checked against a version 2 suite with the content
signature, not the task signature.
`tests/test_prompt_v2.py::test_version_2_changes_the_task_signature_and_not_the_content_signatures`
holds this.

**2. Correction to D009: temperature-0 output is not repeatable from the
weights on this machine.** D009 gave as a reason for temperature 0 that
"greedy decoding makes the single trial per task repeatable from the
weights". That reason is withdrawn. Temperature 0 and `max_tokens` 96 stay
the protocol; what goes is the claim that a second generation returns the
same text.

The repeat check D011 part 5 fixed for the decisive run was run against
the version 2 smoke instead, since no decisive run exists: the tasks at
positions `random.Random(20261202).sample(range(120), 30)` of the seed-101
suite, each arm, sent by `experiments/local_llm/repeat_check.py` to a
fresh server per arm (2 threads, `llama-cpp-python` 0.3.38, the D009 and
D011 weights by sha256) and compared with the responses the smoke was
scored from. Each fresh server was given a new, empty `--cache` file so
that the regenerated texts are kept; all 60 calls are logged as misses.

| Arm | Compared | Texts that differ | Pass changed | No-answer changed |
|---|---|---|---|---|
| `qwen2.5-1.5b-instruct-q4_k_m` | 30 | 2 | 0 | 0 |
| `llama-3.2-3b-instruct-q4_k_m` | 30 | 3 | 0 | 0 |

5 of 60 differ. D011's own line is "more than 3 of 60 means the run is not
repeatable from the weights at this thread count and the write-up must say
so". This is that statement. Three of the five differ only in the stated
confidence; one changes an exposure class (`CRITICAL` to `HIGH`); one
changes the verdict (`ESCALATE` to `MATCH`). All five tasks fail under
both texts. Evidence:
`experiments/local_llm/results/repeat-check-smoke-v2-2026-12-03/`
(`regenerated.jsonl`, `server_calls.jsonl`, `repeat_check_stdout.json`,
`summary.json` written by `experiments/local_llm/repeat_compare.py`).

How the D012 and C16 figures are now read:

- 19/120, 38/120, 1.000 and 0.908 are each **one draw** from a generation
  process that does not return the same text every time. The stored
  completions are the record and they replay exactly; a regeneration from
  the weights need not reproduce them.
- In this sample no pass and no no-answer changed (7 and 10 passes, 0 and
  1 no-answers, in the 30 tasks per arm, under both texts). The sample has
  no interval and holds only 1 of the Llama arm's 11 no-answers.
- The independent verification reported, from its own regeneration of 8
  tasks per arm chosen by it (logs outside this repository; not reproduced
  here): 2 of 8 texts differ for each arm; the same Qwen request returned
  different texts within one server session; and 1 of 3 regenerated Llama
  no-answers came back with its closing brace (parseable, still wrong).
- The Qwen arm's gate failure is 7 passes short (19 of 120; the floor is
  25 of 120 and the gate needs more than the floor). Nothing observed
  moves a pass, so that failure is not put in doubt by this. The Llama arm's failure is on parse rate
  (109 parsed; 114 needed). Whether a full regeneration could reach 114 is
  **not established either way**. The attempt ends regardless: D005 needs
  both arms to pass and the Qwen arm does not.
- The D010 smoke (version 1, C15) was generated the same way and is also
  one draw. It was not regenerated.

Not established: the mechanism. The 8 Llama requests that were generated
twice during the smoke, across a server restart, returned identical texts
8 of 8 (read from the smoke's cache files, which are not committed). Thread count, and state carried in the server between requests
that share a long prompt prefix, are candidates; neither was isolated.

For any later run: the first response is the record, the repeat check is
reported with it, and a claim that rests on a margin of a few tasks out
of the sample size must say that the margin is inside regeneration noise
unless more than one generation was scored.

**3. Correction to D012: what the blocker statement measured.** D012 ended
"candidates are 7B-class or larger open models on a GPU, or hosted models
under D005's metered budget. Neither resource exists in this environment
today." As a statement of why H1 is unmeasured that sentence claims more
than was measured. It is replaced by this:

Measured, on the train seed: three CPU-served arms of 1.5B to 3B
parameters failed the D005 smoke gate (D010, D012). The attempt ended by
D005's rule, not because a resource ran out.

Not measured, and not ruled out:

- A 7B-class 4-bit model served on this machine's CPUs. The machine has
  8 vCPUs and 31 GB of memory and no GPU; a 7B Q4_K_M file is about 4.7 GB
  and fits. No such model was downloaded or called.
- `qwen2.5-3b-instruct-q4_k_m` under prompt version 2. Its version 1
  failure was format (31 strict passes, 51 with bare words quoted, D010),
  and version 2 is the format fix. D011 did not run it because that would
  have been a second replacement.
- Any hosted model. No hosted-model key is configured for this project
  (D009); that is a fact about configuration, not a measurement.

Cost of a 7B arm on this machine (**estimate, extrapolated, not run**).
CPU-seconds per call divided by the size of the weights file is close to
constant across the two arms measured, at 2 threads:

| Source | Arm | CPU-s per call | File bytes | CPU-s per call per GB |
|---|---|---|---|---|
| repeat check, load average 0.9 to 4.0 | Qwen 1.5B | 20.4 (613.27 / 30) | 1,117,320,736 | 18.3 |
| repeat check, load average 1.4 to 3.9 | Llama 3.2 3B | 39.0 (1,171.49 / 30) | 2,019,377,696 | 19.3 |
| D012 smoke, load average 13 to 28 | Qwen 1.5B | 35.3 (4,237.0 / 120) | 1,117,320,736 | 31.6 |
| D012 smoke, load average 13 to 28 | Llama 3.2 3B | 62.4 (7,986.3 / 128) | 2,019,377,696 | 30.9 |

For a 4,683,074,240-byte file (the size Hugging Face reports for
`bartowski/Qwen2.5-7B-Instruct-GGUF`, `Qwen2.5-7B-Instruct-Q4_K_M.gguf`;
used here as a size only, not declared as an arm) that gives about 88
CPU-seconds per call on a quiet machine and about 146 under the load the
smoke ran in:

| Step | Calls | CPU-seconds, quiet | CPU-seconds, loaded |
|---|---|---|---|
| Smoke, one 7B arm | 120 | 10,600 | 17,500 |
| Seed-7 run, one 7B arm | 3,000 | 264,000 | 438,000 |
| Seed-7 run, two 7B arms | 6,000 | 528,000 | 876,000 |

Two 7B arms are 1.8 to 3.0 times the 290,000 CPU-seconds D012 estimated
for the pair it tried: 147 to 243 CPU-hours, which is 18 to 30 hours of
wall time with all 8 vCPUs given to it. The extrapolation is linear in
file size from two points, both under 2.1 GB, and is unchecked above that.
With D011's cache and prefetch a run of that length can be stopped and
continued, so the cost does not rule the arm out; it has not been spent.
Whether a 7B model passes the gate is unknown.

So the reason H1 is `unmeasured` is: one attempt ended at the smoke gate,
and no second attempt has been made. A second attempt is a new dated entry
that names two arms and one alternate with file hashes before any call.
This entry is not that entry and declares nothing.

**Reversal.** If a repeat check at a fixed thread count on an otherwise
idle machine returns 60 of 60 identical texts, part 2's withdrawal is
narrowed to "not repeatable under shared load" by a dated entry.

**Checked by.** `tests/test_prompt_v2.py` (part 1);
`tests/test_local_smoke_evidence.py` (part 2: the committed regenerated
texts give the committed summary, 5 of 60 differ, no pass or no-answer
changes, every repeat call is a seed-101 smoke request, C16 carries the
qualifier).

## D014 (2026-12-03): second H1 attempt: two arms and one alternate, named before any call

Written before any call to any of the three models below on any lossbench
prompt, and before any seed-7 call by any model. H1 is `unmeasured` when
this entry is written. D012 ended the first attempt at the smoke gate and
D013 said what a second attempt needs: "a new dated entry that names two
arms and one alternate with file hashes before any call". This is that
entry.

**What is not changed.** Prompt version 2 (D011), the scorer, the
verifiers, the gold answers, the D002 rule, the D005 suite (seed 7, 3,000
tasks, 1 trial, `max_steps=1`), the D005 smoke gate (seed 101, 40 tasks per
domain; both arms parse at least 95% and pass above the modal floor), the
D007 and D008 thresholds, temperature 0 and `max_tokens` 96 (D009), the
checkpointed generation, repeat check and validity annex of D011 parts 5
and 6, and D013's reading of temperature 0 (the first response is the
record).

**Arms.** Ids are the strings sent to the endpoint. All three files were
downloaded on 2026-12-03 and their sha256 computed on this machine; each
equals the value the Hugging Face API reports for the file.

| Role | Id | Weights | Bytes | File sha256 |
|---|---|---|---|---|
| arm | `qwen2.5-7b-instruct-q4_k_m` | `bartowski/Qwen2.5-7B-Instruct-GGUF` at revision `8911e8a47f92bac19d6f5c64a2e2095bd2f7d031`, `Qwen2.5-7B-Instruct-Q4_K_M.gguf` (Apache-2.0) | 4,683,074,240 | `65b8fcd92af6b4fefa935c625d1ac27ea29dcb6ee14589c55a8f115ceaaa1423` |
| arm | `phi-4-mini-instruct-q4_k_m` | `bartowski/microsoft_Phi-4-mini-instruct-GGUF` at revision `7ff82c2aaa4dde30121698a973765f39be5288c0`, `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` (MIT) | 2,491,874,688 | `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2` |
| alternate | `qwen2.5-3b-instruct-q4_k_m` | `Qwen/Qwen2.5-3B-Instruct-GGUF` at revision `7dabda4d13d513e3e842b20f0d435c732f172cbe`, `qwen2.5-3b-instruct-q4_k_m.gguf` (Qwen Research licence: research use) | 2,104,932,768 | `626b4a6678b86442240e33df819e00132d3ba7dddfe1cdc4fbb18e0a9615c62d` |

H1-RUN-MODELS: qwen2.5-7b-instruct-q4_k_m, phi-4-mini-instruct-q4_k_m

**Why these.** The first attempt's arms were 1.5B to 3B and sat at the
level of a constant answer (D012). D013 priced a 7B arm on this machine
and did not rule it out; the Qwen 7B file is the one D013 used for its
size. The second arm is a different family at 3.8B parameters, about half
the cost per call, so that a flip, if one is seen, is not a statement about
one family at two sizes (the weakness D009 recorded). Two 7B-class arms
were not chosen because of cost alone (below). The alternate is the Qwen 3B
file of D009. It failed the first attempt's smoke under prompt version 1 on
unquoted enum values, which version 2 addresses; it has never been called
under version 2 (D013 lists it as not ruled out). Naming it here is a
choice made knowing its version 1 completions, and is stated as such.

No lossbench prompt was sent to any of the three before this entry. What
was sent, to choose on cost and to check that each file's chat template
loads: three calls each to the two arms on a filler text of about 500
tokens (timing only, outputs discarded), and one call to each of the three
on the question "What is the capital of France?" with a JSON answer form.
All three answered that question with one JSON object.

**If an arm fails the smoke.** D005's rule, unchanged: the failing arm is
replaced once by the alternate, by a dated entry before the alternate's
first call, and only the replacement is smoked. If both arms fail, or the
replacement fails, the attempt ends and H1 stays `unmeasured`. The gate is
not run twice on one arm: by D013 a smoke is one draw, and a second draw
taken because the first one failed would be a choice made on the outcome.
If an arm clears or misses a gate threshold by 3 tasks or fewer, the entry
that records the outcome says so.

**Order of work.**

1. Smoke: seed 101, 40 tasks per domain, both arms, 240 calls, from a clean
   clone of the commit that carries this entry. Generated through the D011
   cache, scored once by `scripts.full_run`. Never scored for H1. The
   lookup comparator (C11) on the same 120 tasks is printed next to the
   arms by the annex, as in D012.
2. If both arms pass: a dated entry records the outcome and the go
   decision, and the D005 run starts from a clean clone of the commit that
   carries it. Stage 1 (`prefetch.py`, seed 7, 3,000 tasks per arm, one
   caching server per arm), then stage 2 (`scripts.full_run` once), then
   the repeat check and the annex, exactly as D011 part 5 and part 6.
3. The verdict is the `h1` block of the stage 2 `intervals.json`, read as
   D002 says, and is reported whatever it is.

**Cost, and what happens if the run is interrupted.** Estimate, not a
measurement: on the filler text, with 4 threads and a 1-minute load
average of 7 to 11 from other work on the machine, the 7B file took 78 to
144 CPU-seconds and 20 to 40 wall seconds per call, and the 3.8B file 84
to 137 CPU-seconds and 28 to 50 wall seconds under heavier load. The
smoke's server log replaces these figures. 6,000 calls are then expected
to take between 13 and 30 hours of wall time here, depending on what else
the machine is doing. The run is not shortened to fit: D005 fixes 3,000
tasks, and a smaller suite would be a different, weaker test. It may span
sessions. The cache files are the checkpoint and live outside the
repository; a session that ends before stage 2 commits nothing from the
run but its cost and its call count (D011 part 5), records where the cache
files are and how many requests they hold, and leaves H1 `unmeasured`.
A later session continues from the cache with the same arguments. No
completion is read, scored or summarised before stage 2 finishes.

The server log now records the thread count of each call
(`experiments/local_llm/serve.py`), since D013 named thread count as a
candidate for the non-repeatability and the count may differ between
sessions of one run.

**What a verdict will and will not mean, fixed now.** It is about one pair
of 4-bit quantised open models on one suite seed, one generation per task
at a temperature-0 setting that is not repeatable on this machine. The
rule's power is below 80% even at a 2.43-point gap with strongly skewed
errors (D011 part 1), so `not_observed` or `no_verdict` is weak evidence of
absence. The annex prints the lookup comparator beside the arms; if it
passes more tasks than both, the write-up says the verdict concerns two
models below a lookup table. This is the second attempt at the gate; no
seed-7 result exists from the first, so there is no earlier H1 look to
correct for.

**Reversal.** A change of arms other than the one replacement, or any
change to the protocol after the first seed-7 call, makes the verdict post
hoc.

**Checked by.** `tests/test_local_smoke_evidence.py` (the declaration, the
recorded hashes), `tests/test_local_llm_cache.py` (the log field).


## D015 (2026-12-03): outcome of the second attempt's smoke: both arms pass the gate; the seed-7 run may start

Written after the D014 smoke was scored and before any seed-7 call by any
model. H1 is `unmeasured` when this entry is written and stays so until
stage 2 of the seed-7 run has finished and a later entry records it.

**What ran.** Commit `c5684d41d348f10204f23313efb938501828829a`, clean clone,
prompt version 2, seed 101, 40 tasks per domain, both D014 arms,
temperature 0, `max_tokens` 96. Generated through the D011 cache (one
server per arm, 4 threads each, 240 generated calls, none twice), then
scored once by `scripts.full_run` with all 240 requests answered from the
cache and none generated. Artifact:
`experiments/local_llm/results/smoke-seed101-attempt2-2026-12-03/`.

| Arm | Parse rate | Pass | Modal floor | Gate |
|---|---|---|---|---|
| `qwen2.5-7b-instruct-q4_k_m` | 1.000 (120/120) | 0.617 (74/120) | 0.208 (25/120) | **pass** |
| `phi-4-mini-instruct-q4_k_m` | 1.000 (120/120) | 0.683 (82/120) | 0.208 (25/120) | **pass** |
| lookup table, no parameters (C11) | n/a | 0.625 (75/120) | 0.208 | not an arm |

Neither arm is within 3 tasks of a threshold (D014): the parse threshold
is 114 of 120 and both parse 120; the floor is 25 passes and the arms
pass 74 and 82. No provider error, no no-answer.

**Decision.** D005 and D014 step 2: both arms pass, so the D005 run goes
ahead with the two D014 arms. The alternate is not used. Nothing in the
protocol changes. The decision follows from the gate and was not a
choice.

**What the smoke shows (train seed; diagnostic, not H1 evidence).**

- The 7B arm passes one task fewer than the lookup table (74 against 75)
  and the 3.8B arm seven more (82). On the smoke, one of the two arms is
  not above a table with no parameters. D014 fixed what the write-up says
  if that holds for both arms on seed 7; here it holds for one.
- The smaller model passes more tasks than the larger one. By domain
  (payment repair, reconciliation, settlement; 40 each): the 7B arm 19,
  27, 28; the 3.8B arm 24, 24, 34; the lookup 29, 21, 25.
- Neither arm errs on any of the 13 CRITICAL tasks. If that repeats on
  seed 7 the D007 tail guard applies to the lower-loss arm.
- Strict and lenient readings agree (`format_only_rescued` 0 and 0).
- `scripts.full_run` and the annex compute the D002 block on whatever
  they are given, so the artifact holds one for these 120 train-seed
  tasks: `not_observed`, the 3.8B arm ahead on pass rate and on loss
  under both profiles, with intervals that include zero. That block is
  not the H1 verdict and is not quoted as one (D005: the smoke "is never
  scored for H1"; the contamination certificate is `valid: false`). It is
  recorded here because it has been seen before the seed-7 run. The
  seed-7 protocol was fixed before it existed and is not changed by it.
- Every figure is a single draw (D013).

**One thing that did not go as scripted.** The scratch driver that was to
start stage 2 waited with `pgrep -f` for the two prefetch clients to
exit. The pattern also matched the shell that had launched the first
server, whose command line contains the prefetch command as text, and
that shell would only exit with its server. The second client finished
at about 22:36 UTC and the driver did not move. At 22:44:51 UTC the
launching shell (not a server, not a client) was sent TERM; the driver
then ran as written: it stopped both generating servers, started the
scoring server on the two cache files and ran `scripts.full_run` once
and the annex once. No request was generated after the clients finished,
no completion was read before stage 2, and the scored run is the first
and only one. The seed-7 driver waits on process ids.

**Cost (observed, server logs in the artifact).** 240 generated calls,
0 USD, no GPU, no labels:

| Arm | Generated calls | Wall seconds in the model | CPU-seconds | Prompt tokens | Completion tokens |
|---|---|---|---|---|---|
| `qwen2.5-7b-instruct-q4_k_m` | 120 | 18,176.2 | 30,141.7 | 77,451 | 4,548 |
| `phi-4-mini-instruct-q4_k_m` | 120 | 17,125.7 | 26,766.6 | 71,584 | 5,056 |

The two servers ran at the same time, 4 threads each, on 8 shared cores
with a 1-minute load average of 4.9 to 36.1 from other work. Per call the
7B arm took 28.7 to 383.6 wall seconds (median 147.3) and 111.7 to 424.3
CPU-seconds (median 256.8); the 3.8B arm 68.5 to 352.8 wall seconds
(median 135.0) and 138.2 to 356.3 CPU-seconds (median 215.9). CPU-seconds
per call rise with the load, so they overstate what the model needs on a
quiet machine. The scoring run's 240 requests were cache hits.

**Cost of the seed-7 run, replacing D014's figure (estimate, not run).**
D014 expected 13 to 30 hours of wall time for 6,000 calls. At the smoke's
mean rates (151.5 and 142.7 wall seconds per call) 3,000 calls per arm,
both arms at once, take about 126 hours, a little over 5 days, and about
1.42 million CPU-seconds. At the shortest calls the smoke saw the figure
is 1 to 2.4 days. The run is not shortened (D005). It will span sessions.
D014's interruption rule holds: the cache files are the checkpoint; a
session that ends before stage 2 commits the cost and the call count and
where the cache files are, and nothing else.

**How the seed-7 run is started.** From a clean clone of the commit that
carries this entry. Stage 1: one caching server per arm, 4 threads, and
`prefetch.py --seed 7 --n-tasks 3000` for each arm. Then stage 2
(`scripts.full_run` once against a server that reads both cache files),
the annex, and the repeat check of D011 part 5 with a fresh server per
arm. No completion is read, scored or summarised before stage 2.

**Reversal.** A seed-7 run from another commit, with other arms, or
scored before the caches hold all 6,000 requests would not be the D005
run.

**Checked by.** `tests/test_local_smoke_evidence.py` (the arms and the
declaring commit, the replay, the gate outcome, the annex, that every
generated call answers a seed-101 smoke prompt, H1 row).


## D016 (2026-12-05): outcome of the second attempt's seed-7 run: H1 tested; verdict `not_observed`; corrections to D015

Written after stage 2, the validity annex and the repeat check finished. This is the outcome entry D014 required. It changes no arm, threshold, prompt, scorer or protocol. The result is the pre-registered D005 run, not a post hoc rerun.

**What ran.** Commit `2e07d855f9767e779c354ed5317f28831e71011e`, clean clone, prompt version 2, seed 7, 3,000 tasks, 1 trial, `max_steps=1`, the two D014 arms, temperature 0, `max_tokens` 96. Stage 1 generated 3,000 requests per arm into the two cache files, with no request generated twice. Stage 2 scored once; all 6,000 scoring requests were cache hits and none was generated. The contamination certificate is valid (`signature_overlap` 0.0, `content_overlap` 0.0). The canonical artifact is `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/`; the same standard files plus the local-server evidence are mirrored at `experiments/local_llm/results/h1-seed7-attempt2-2026-12-05/` because that is where the local-model evidence is reviewed. The repeat evidence is `experiments/local_llm/results/repeat-check-h1-seed7-2026-12-05/`. `workload.duckdb` is not committed, as before. `server_calls.jsonl` is the two generating servers' 6,000 miss rows followed by the scoring server's 6,000 hit rows. The mirror also carries `q7.cache.jsonl` and `phi.cache.jsonl`, the unaltered generation caches in the server's cache format, because this non-repeatable measurement is the final H1 evidence rather than a smoke.

**Verdict, exactly as the frozen rule reports it.** The H1 block is model evidence, status `tested`: **supported 0, not observed 1, no verdict 0, ineligible 0**. The one model pair is `not_observed` because no profile has Holm-adjusted `p_flip` below 0.05. H1 is therefore measured on this pair and is not supported. This entry does not claim the hypothesis is false in general.

| Arm | Parse | Pass | Reconciliation loss | Principal-risk loss | ECE | Runner errors | No answer |
|---|---|---|---|---|---|---|---|
| `qwen2.5-7b-instruct-q4_k_m` | 1.000 | 0.6467 (1,940/3,000) | 3,465.4 | 303,397.0 | 0.3298 | 0 | 0 |
| `phi-4-mini-instruct-q4_k_m` | 1.000 | 0.6890 (2,067/3,000) | 2,890.8 | 245,544.0 | 0.3060 | 0 | 0 |
| modal floor | n/a | 0.2477 | 23,474.8 | 31,617,079.0 | 0.0177 | 0 | 0 |
| lookup table, no parameters (annex) | n/a | 0.7350 | 3,277.6 | 303,393.0 | n/a | n/a | n/a |

The accuracy ordering and the loss ordering do not disagree: the 3.8B Phi arm is both more accurate and lower-loss than the 7B Qwen arm under both cost profiles. The error-rate difference (Qwen minus Phi) is 0.0423 [0.0243, 0.0600]; the loss differences are 574.6 [193.79, 951.625] under `reconciliation` and 57,853 [19,835.85, 95,763.125] under `principal_risk`. Both point in the same direction, so `p_flip` is 1.0. The rank-disagreement share is 0.0017.

**Unflattering validity evidence, reported with the verdict.** The cheap lookup table passes 0.735, more tasks than either model (0.6467 and 0.6890). By D014 the verdict therefore concerns two models below a lookup table on pass rate; it says nothing about stronger models. Neither model errs on any of the 309 CRITICAL tasks. The tail guard records that CRITICAL is a zero-error severity for the lower-loss arm; it clears under `reconciliation` and does not clear under `principal_risk`, but no flip exists under either profile, so the guard changes no verdict. Severity differences are mixed in sign: Qwen errs more on LOW and HIGH tasks and less on MEDIUM tasks. Strict and representation-lenient readings agree exactly (`format_only_rescued` 0 for both arms). Intervals resample tasks within this one suite seed; generation is one draw per task; the rule's power is limited as D014 states.

**Format disclosure (verifier finding F3).** The scorer's parse rate of 1.000 for Phi depends on accepting a Markdown-fenced JSON object. All 3,000 Phi completions are wrapped in a Markdown `json` code fence, and bare `json.loads` accepts 0 of them; all 3,000 Qwen completions are bare JSON. Accepting fenced output predates this attempt (`src/lossbench/eval/harness.py`) and is not a protocol change, but the bare-JSON reading is not 1.000 for Phi. The strict scorer's reading and the lenient format audit nevertheless agree on pass/fail for every task.

**Repeat check, and what "no cache" meant (verifier finding F4).** A fresh server per arm regenerated the fixed sample of 30 requests per arm. Each repeat server was given a **new empty cache file** so the regenerated texts would be retained; because the file began empty, this was functionally equivalent to no cache for those 30 requests. Every repeat call is a miss. All 60 regenerated texts are byte-identical to the texts scored, with no pass or no-answer change. This does not contradict D013: 5 of 60 texts differed in the earlier smoke repeat check, and the seed-7 figures remain single draws.

**Correction to D015's cost medians (verifier finding F2; post hoc correction).** D015 called the 61st of 120 sorted values a median. The medians of the 120 generated smoke calls are: Qwen 7B 146.4731 wall seconds and 256.17 CPU-seconds per call; Phi 134.21525 wall seconds and 213.275 CPU-seconds per call. D015's printed values (147.3 / 256.8 and 135.0 / 215.9) were the 61st sorted values. No gate, decision or H1 figure depends on them.

**Cost of this seed-7 measurement (observed from the server logs).** 0 USD, 0 GPU-seconds, 0 human labels. The scored suite is synthetic; the two models are the quantised GGUF files and hashes declared in D014.

| Stage | Calls | Wall seconds in the model | CPU-seconds | Prompt tokens | Completion tokens |
|---|---|---|---|---|---|
| Qwen generation | 3,000 misses | 92,120.5 | 283,325.9 | 1,931,033 | 113,834 |
| Phi generation | 3,000 misses | 64,220.0 | 174,384.9 | 1,784,836 | 124,900 |
| Scoring | 6,000 hits | 0.0 | 0.0 | 0 generated | 0 generated |
| Qwen repeat check | 30 misses | 645.9 | 2,537.8 | 19,156 | 1,121 |
| Phi repeat check | 30 misses | 400.5 | 1,573.5 | 17,648 | 1,206 |

The generation ran from 2026-12-03 22:55 UTC to 2026-12-05 00:31 UTC on the shared 8-core machine (1-minute load 3.44 to 34.29 in the call logs). CPU-seconds count all busy threads on that shared machine and are not a hardware-independent model cost.

**Replacement of the stale checkpoint pointer (verifier finding F6).** The temporary `/tmp/lb-r6/seed7/` checkpoint is no longer the evidence reference. The committed references are the canonical artifact, the local-evidence mirror, and the repeat-check directory named above. The generation caches are committed in the local-evidence mirror in the same server-cache format already used for repeat evidence; together with the completions and call logs they are the audit surface. The scratch copies may be deleted with the VM without loss of the evidence chain.

**Reversal.** A different model pair, another suite seed, repeated generations, or stronger models are new measurements. They can supersede the scientific picture but cannot alter what this run measured.

## D017 (2026-12-05): bounded vNext hidden-state construct-validity extension, before any model run

Written before any model inference on the extension it governs. This is a new bounded protocol, not an amendment to D005 and not a reinterpretation of the seed-7 result. D016 remains the only pre-registered real-model H1 measurement and remains `not_observed`; nothing in this entry hides, weakens or replaces that negative result.

**Reason.** The seed-7 validity annex measured a cheap signal-to-answer lookup table passing 0.735, above both local models, while the rule oracle reached 1.0. That is direct evidence that the canonical suite can be solved largely by explicit-rule/table lookup. The highest-weighted construct defect is therefore not another model run on the same suite; it is a smaller extension that first proves its trivial floors are low.

**Decision.** `docs/VNEXT-HIDDEN-STATE.md` fixes a bounded v0 protocol: noisy witness evidence over a multi-step payment state, non-trivial reconstruction/reconciliation, no explicit signal-to-answer key in the input state, fixed train/evaluation seeds, fixed schema-only/modal/explicit-lookup/naive-latest/oracle controls, fixed gates, exact discrete power calculations, and exact control-cost accounting. The floor measurement uses no model inference. A model pilot may be considered only after those gates are measured and reported.

**Scope.** The v0 measurement is synthetic and verifier-as-oracle. It is construct-validity evidence about susceptibility to trivial lookup, not external financial validity, not human agreement, and not H1 evidence. It is not integrated into `DOMAINS`, `scripts.full_run`, the D005 seed-7 suite, or the H1 decision rule.

**Reversal.** A generator, control, seed, sample-size, endpoint, power-rule or threshold change after the corresponding measurement is seen requires a new dated entry and post-hoc labelling of the affected comparison. Failure of a preregistered floor gate is a reportable result, not something to tune away silently.

## D018 (2026-12-05): outcome of the D017 hidden-state floor measurement; no protocol change

Written after the control-only measurement fixed in D017 was run. This entry records the outcome; it changes no seed, task, control, gate, endpoint, power rule, scorer, H1 rule or D016 interpretation.

**What ran.** `experiments/vnext_hidden/measure_floors.py` generated the fixed train/evaluation split and scored the five registered deterministic controls. No model inference was run. The committed artifact is `experiments/vnext_hidden/results/floor_measurement_v0.json`. Its recorded measurement revision is `483e4482e1c19ab6a216278579d226584273241d`, clean at measurement time, and that revision is an ancestor of the commit carrying this entry.

**Observed control result.** On the fixed 600 evaluation tasks (seeds 7001, 7002 and 7003; 200 each): `schema_only` passed 0/600, train-fitted `modal_constant` 60/600 (0.1000), `explicit_lookup` 172/600 (0.2867, exact upper 95% binomial bound 0.3186065030), `naive_latest` 318/600 (0.5300), and `evidence_oracle` 600/600 (1.0000). The strongest non-oracle trivial control is `explicit_lookup`. All four D017 gates pass: no explicit answer keys in input states, zero train/evaluation exact state or prompt overlap, oracle ceiling at least 0.98, every trivial control below 0.45 with exact upper 95% bound below 0.50, and oracle minus `naive_latest` at least 0.10.

**Power and cost recorded before any model run.** At n=600 against the 0.2867 floor, the registered exact McNemar planning enumeration under independent Bernoulli correctness gives minimum model pass rates of 0.364 for power 0.80 and 0.377 for power 0.90 on the fixed 0.001 grid. The independence assumption is a planning assumption only. Observed measurement cost was 0 model calls, 0 model tokens, 0 GPU-seconds, 0 USD, 0 human labels, 8.223404066 wall seconds and 8.190761712 process CPU-seconds on the shared VM. Prompt byte/whitespace summaries are exact in the artifact. The artifact's future local-model cost figures are estimates only and are marked as such.

**Interpretation boundary.** The extension is evidence that the specific explicit-signal lookup defeat does not transfer trivially to this hidden-state v0 surface. It is still synthetic and self-oracled; the perfect oracle is a consistency ceiling, not independent label validation. Its richer output contract means its pass rates are not numerically comparable with the canonical seed-7 pass rates. It does not support H1 and does not erase the seed-7 result: D016 remains `not_observed`, with both measured models below the canonical cheap lookup comparator.

**Reversal.** Any change to the generator, controls, fixed seeds, output contract, gates, model-pilot endpoint or power rule after this measurement is a new measurement and needs its own dated entry. Failure to preserve that boundary invalidates the preregistered reading of this floor result.

## D019 (2026-12-05): secondary noise-comparator power reading for the v0 pilot, post hoc but before any model run

Written after the D018 floor measurement was seen and after a scratch calculation showed the numerical consequence of using `naive_latest` as the comparator. It is therefore **post hoc** relative to the v0 floor measurement. It is still before any model inference on the hidden-state extension. It changes no measured control rate, gate, seed or primary D017 endpoint.

**Issue.** D017 fixed the primary future power endpoint against the strongest non-oracle *trivial* control (`explicit_lookup`). D018 measured `naive_latest` at 0.5300. That control is not a pure lookup arm because it performs multi-step state updating, but it is still a small deterministic comparator and is stronger than the trivial floor. A future model that beats 0.2867 while losing to 0.5300 would not be strong evidence of useful hidden-state reconciliation.

**Decision.** The v0 artifact must carry a clearly labelled secondary power block for `naive_latest` alongside the primary explicit-lookup block, using the same exact McNemar enumeration and independence planning assumption. A future pilot report must present both comparisons. Beating the explicit lookup floor is necessary for the narrow anti-trivial-lookup reading; beating `naive_latest` is necessary before describing the model as reconstructing noisy multi-step state better than the shallow deterministic comparator. Neither comparison is an H1 test.

**Post-hoc status.** Because this sharpening was written after the control measurement, the secondary power numbers are post hoc planning evidence. They are nevertheless fixed here before any model result exists. Any later change to this comparator rule requires another dated entry.

## D020 (2026-12-05): regeneration of the v0 floor artifact for the D019 secondary power block

Written after D019 and before any model inference. The floor artifact was regenerated once to add the secondary noise-comparator power calculations required by D019. The generator, tasks, controls, gates, primary endpoint and all measured control outcomes are unchanged. The regeneration is a provenance update, not a new control measurement and not a model result.

The artifact now records measurement revision `5e41d096e000a24723de21d91f231ffcdfca7758`, clean at measurement time. Its observed process cost for the regenerated measurement was 15.943521711 wall seconds and 15.374044877 CPU-seconds on the shared VM; the increase over D018 is the added exact secondary power enumeration. D018's control outcomes remain exact: `schema_only` 0/600, `modal_constant` 60/600, `explicit_lookup` 172/600, `naive_latest` 318/600, `evidence_oracle` 600/600, all gates passing.

The secondary block is post hoc relative to the floor measurement as D019 states. Against `naive_latest` at 0.5300, the exact independent-Bernoulli McNemar planning enumeration at n=600 gives minimum model pass rates of 0.612 for power 0.80 and 0.625 for power 0.90 on the fixed 0.001 grid. This sharpens interpretation but does not alter the primary D017 endpoint or make the extension H1 evidence.

## D021 (2026-12-05): publication-path repair wave; no measurement change

Written after the round-12 adjudication recorded that the HF publisher read
a flat `artifacts/leaderboard.json` that no run writes, so every built card
reported no model results while the seed-7 artifact sat in its nested run
directory. This entry covers a maintenance wave only. It changes no seed,
task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text or
measured outcome, and it is not a new measurement.

**Decisions.**

1. The published eval split is the suite the measurement was scored on:
   seed 7, 1,000 tasks per domain (the D002 layout). `packaging/hf/publish.py`
   previously shipped seed 777, which no run was ever scored on; the coverage
   note then described a prefix of a suite the scores did not come from.
   Train stays seed 101, 500 per domain. Because both splits are pure
   functions of the generator at fixed seeds, this is a selection correction,
   not new data.
2. The publisher discovers the run to render by scanning `artifacts/<run_id>/`,
   preferring the most recent complete real-inference run. The run's
   `leaderboard.json`, `runconfig.json` and `report.md` ship byte-for-byte;
   where the archived report's honest-limits text predates a correction, the
   card carries an erratum next to the table rather than editing the
   artifact. The committed seed-7 and hidden-state artifacts are not altered.
3. The report template's honest limits are prompt-version-aware: the
   "reconciliation prompt does not state every rule" line is emitted for
   prompt version 1 runs only, because version 2 states the rules. The
   regenerable stub artifact is regenerated under the corrected template;
   its scores are unchanged because the stub is deterministic and the change
   is prose-only.
4. `scripts/full_run.py` refuses `--n-tasks` values that are non-positive or
   not divisible by the domain count, and non-positive `--trials`, before
   any output exists. Previously a non-divisible count was rounded down
   silently while the metadata recorded the requested number, and a
   non-positive count crashed after partial output.
5. The live Hugging Face dataset is stale (pre-measurement: retracted
   divergence language, false-success zeros, prompt-v1 seed-777 rows, an
   eval.yaml shape the Hub rejects). Republishing requires a write token no
   automation environment holds; `packaging/hf/README.md` records the exact
   block. Nothing in this wave claims a live republication or a release tag.

**Reversal.** Any change to the discovery ranking, the published split
layout, or the input-validation rule after a real publication exists is a
new dated entry. If the seed-7 artifact is ever superseded by a new
pre-registered run, the discovery order picks the newer complete run
automatically and the card must be re-inspected before upload.

## D022 (2026-12-05): publication exactness corrective; no measurement change

Written after adversarial verification of the D021 corrective. This entry
covers publication mechanics only. It changes no seed, task, control, gate,
endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or
raw artifact byte.

**Decisions.**

1. A partial same-seed leaderboard's coverage must be described as the
   stratified per-domain prefix actually scored: the first `n_tasks/3` rows
   within each domain block, with exact concatenated-file row ranges and an
   exact fraction. It must not be called a contiguous first-`n` subset. If
   seed metadata is missing or differs from the shipped eval seed, coverage
   of the shipped split is unknown even when the task count equals the row
   count.
2. Filesystem mtimes are not provenance. When a real results table is
   rendered, `leaderboard.json`, `runconfig.json` and `report.md` are all
   required. Publication fails closed before output generation if any is
   missing, or if the runconfig/report content metadata does not match the
   leaderboard. When all checks pass, all three files are copied
   byte-for-byte.
3. Leaderboard metadata used by publication arithmetic is validated:
   `max_steps` must be exactly one; present `n_tasks` values must be
   positive integers divisible by the domain count; present seeds and
   trial counts must be integers; `partial` must be boolean when present,
   and a partial leaderboard must carry its explanatory `partial_note`.
   Malformed or empty real boards do not outrank publishable real boards in
   discovery. An explicitly supplied missing run directory fails fast.
4. Accepted residual, consciously documented rather than hidden: ordering
   among equally publishable runs still uses the timestamp-prefixed run
   directory name, and report matching uses the report's recorded
   `generated_at` and `cost_model` because the report schema carries no
   run-id field. The runconfig schema likewise carries no `generated_at`, so
   its association with the report is transitive through leaderboard metadata
   rather than a direct timestamp comparison. `--per-domain` remains a
   validated test/debug override with
   no separate semantic upper bound; the coherence check against leaderboard
   `n_tasks` is the binding constraint.

**Reversal.** A future report schema with a run-id field should match on it
in addition to generation metadata. Any relaxation of the fail-closed
three-file provenance rule after a real publication exists requires a new
dated entry and exact weakening of the publication documentation.

## D023 (2026-12-05): publication metric validation and output replacement; no measurement change

Written after round-13 corrective-2 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. A metric's JSON type is not its semantic validity. Required and optional rate-like measurements rendered or copied (`pass_at_1`, `pass_k`, optional `pass_at_k` and `retry_assisted_pass`, `false_success_rate` when present, `parse_rate`, `error_rate` and ECE) must be finite numbers in the inclusive interval [0, 1]. `severity_weighted_loss` must be finite and nonnegative; present `total_cost` and `mean_duration_ms` values must be finite and nonnegative as well. Strict JSON parsing rejects the non-standard constants `NaN`, `Infinity` and `-Infinity`; Python's default leniency must not turn them into printed measurements. A null ECE remains full_run's explicit non-measurement and is never formatted as a number; a null parse or error rate is invalid. False-success applicability must be boolean when present, an applicable row must carry a measured rate, and a non-null rate without an applicability flag is ambiguous and rejected. A stale numeric rate beside `false_success_applicable: false` remains non-rendered historical metadata but is still range-validated.
2. Payload construction is non-destructive. The payload is built completely in a temporary sibling directory, including validation, rendering, generation and file writes, and replaces an existing output tree only after the build succeeds. POSIX cannot atomically replace one nonempty directory with another, so replacement uses a same-directory backup during the final rename sequence; failures during construction never touch the existing output.
3. Discovery's definition of a publishable real measurement now includes the mandatory three-file provenance match. A shape-valid but provenance-incomplete newer board is malformed for ranking purposes and cannot suppress an older publishable board merely to fail closed later. If no publishable board exists, a malformed `openai_compat` board still outranks stubs/replays so publication fails loudly rather than silently issuing a no-results card.

**Reversal.** Any relaxation of metric-domain validation, strict JSON parsing, non-destructive output replacement, or provenance-aware ranking after a real publication exists requires a new dated entry and exact weakening of the publication documentation. Adding a schema-validated representation for per-row unmeasured metrics may refine rendering but must not turn null into a numeric measurement.

## D024 (2026-12-05): publication coherence corrective; no measurement change

Written after round-13 corrective-3 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. Required publication inputs must be regular readable files, not merely paths for which `exists()` is true. A directory, FIFO, other non-regular object, unreadable file or filesystem `OSError` at `leaderboard.json`, `runconfig.json` or `report.md` is malformed measurement/provenance input, not an unhandled discovery crash. Discovery must rank such a newer board below every publishable real board; an unreadable leaderboard remains malformed evidence when no publishable board exists, so publication fails closed with a controlled error rather than silently issuing a no-results card or leaking a traceback. A readable leaderboard with ordinary JSON syntax errors remains undiscoverable because its runner cannot be established.
2. Metric validation is joint as well as marginal. In the publishable single-step harness configuration, a successful outcome is parsed by construction and provider-error outcomes are disjoint from parsed outcomes. `parse_rate + error_rate` must not exceed 1. By the definitions of the metrics, all-of-k success implies trial-0 success and trial-0 success is included in best-of-k success, so `pass_k <= pass_at_1` and, when present, `pass_at_1 <= pass_at_k`. When `trials=1` (including an absent trials key, which the card renders as one trial), the three pass quantities are the same single-trial quantity and a pass rate cannot exceed `parse_rate`. Small floating-point comparison tolerance does not weaken the rejection of material contradictions.

**Reversal.** Any relaxation of regular-file/readability handling, controlled discovery failure, or joint metric coherence after a real publication exists requires a new dated entry and exact weakening of the publication documentation. A future harness whose metric definitions change must version those definitions rather than publishing rows under the current names.

## D025 (2026-12-05): publication symlink and multi-trial coherence corrective; no measurement change

Written after round-13 corrective-4 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. `Path.exists()` is not the existence test for a malformed leaderboard. It follows symlinks, so a dangling symlink or symlink loop can look absent after discovery has already selected it as malformed measurement evidence. Publication must distinguish a truly absent path from a path that exists in the directory entry sense (`os.path.lexists`) but cannot resolve to a regular readable file. The latter fails closed before output replacement; it must never become a silent no-results payload.
2. Multi-trial metric coherence uses counting inequalities, not single-trial equalities. Because success outcomes are parsed by construction and `parse_rate` is over all `n_tasks * trials` trial outcomes, a complete board must satisfy `parse_rate >= max(pass_at_1 / trials, pass_k, pass_at_k / trials)` when `pass_at_k` is present. `pass_k` already includes the factor of `trials` because every qualifying task succeeds in all of its trials.
3. A numeric `retry_assisted_pass` is impossible when `max_steps=1`: full_run defines that metric as absent in single-shot mode. `null` remains the explicit non-measurement.
4. In a board explicitly marked complete (`partial: false`), pass rates are counts over `n_tasks` tasks, while parse/error rates are counts over `n_tasks * trials` trial outcomes. Values that cannot represent such counts within floating-point tolerance are malformed. Boards marked partial are exempt because an interrupted run's completed denominator is not recoverable from the leaderboard metadata alone; that exemption is documented rather than silently overfit.

**Reversal.** Any relaxation of symlink/non-regular path handling, multi-trial pass/parse inequalities, single-shot retry-metric rejection, or complete-run denominator validation after a real publication exists requires a new dated entry and exact weakening of the publication documentation.

## D026 (2026-12-05): publication artifact path strictness corrective; no measurement change

Written after round-13 corrective-5 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. `max_steps` must be the integer 1, not merely a Python value equal to 1. JSON boolean `true` is not a valid single-shot declaration and must not render as `True step` or collapse through provenance equality.
2. Publication inputs are canonical regular artifact files, not symlinks. A symlink may resolve to readable bytes elsewhere, but it is not the committed artifact path's regular file object and introduces substitution/race ambiguity. Resolving, dangling and looping symlinks at required publication paths are all rejected; absence remains distinct from malformed presence.

**Reversal.** A future artifact layout that intentionally uses symlinked storage must first introduce content-addressed canonical paths and a dated decision entry; it must not rely on byte-following `stat()` alone.

## D027 (2026-12-06): nested multi-trial counting and exact-type provenance corrective; no measurement change

Written after round-13 corrective-6 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. D025's `max(pass_at_1 / trials, pass_k, pass_at_k / trials)` inequality was necessary but not sufficient. Because all-of-k successes are nested in trial-0 success and trial-0 successes are nested in any-of-k success, the minimum successful-and-therefore-parsed fraction is `pass_at_1 / trials + ((trials - 1) * pass_k) / trials` when `pass_at_k` is absent, and `pass_at_k / trials + ((trials - 1) * pass_k) / trials` when `pass_at_k` is present. The second form already accounts for every trial-0 success because any-of-k includes them. This entry supersedes D025's weaker formula, not its fail-closed purpose.
2. Provenance equality for scalar JSON fields is exact-type equality, not Python equality. Integer `1` must not match boolean `true` or float `1.0`; this applies to run identity/configuration fields copied into the payload, including `seed`, `n_tasks`, `trials` and `max_steps`.
3. Required `runconfig.json` and `report.md` symlinks are malformed presence even when dangling; absence remains a distinct missing-file case. An explicit run directory whose `leaderboard.json` is a symlink is likewise malformed presence, not “no leaderboard.” Symlinked parent directories used only as locators are accepted and documented; the three exact artifact file entries must be regular files.

**Reversal.** Any relaxation of nested multi-trial counting, exact-type provenance equality, symlink classification, or exact-file regularity after a real publication exists requires a new dated entry and exact weakening of the publication documentation.

## D028 (2026-12-06): canonical locator and provenance-presence corrective; no measurement change

Written after round-13 corrective-7 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. A symlinked explicit `--run-dir` used as a locator is canonicalized before deriving `run_id`. Acceptance therefore depends on the canonical artifact target, not the symlink alias. The three exact artifact file entries remain regular files and never symlinks.
2. Provenance comparison includes key presence as well as exact JSON type and value. An absent key is not the same representation as explicit JSON `null`. Joint absence in both leaderboard and runconfig is the only legacy-absence case; it means neither artifact records the value and must be documented as such. Present copied runconfig scalar fields for `seed`, `n_tasks`, `trials` and `max_steps` must independently be integer scalars of the appropriate domain before comparison.
3. The operator README must state the exact nested multi-trial formulas, retry-null rule, complete-run denominator grids, partial exemption, comparison/grid tolerances, malformed-presence versus true-absence behavior, canonical locator policy, and retained ordinary-JSON-syntax discovery behavior. Precision in internal decisions is not a substitute for the operator-facing publication contract.

**Reversal.** Any relaxation of canonical locator resolution, presence-aware provenance equality, copied scalar validation, or operator-contract completeness after a real publication exists requires a new dated entry and exact weakening of the publication documentation.

## D029 (2026-12-06): discovered locator canonicalization and operator-contract completion; no measurement change

Written after round-13 corrective-8 adversarial verification. This entry covers publication mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome or raw artifact byte.

**Decisions.**

1. The canonical locator rule applies equally to explicit `--run-dir` symlinks and symlinked run directories discovered under the artifact root. Discovery resolves the locator before deriving provenance, so acceptance depends on the canonical target rather than the alias. The exact artifact file entries inside that target remain regular files and never symlinks.
2. The operator README must state that absent leaderboard `trials` is rendered and analyzed as exactly one trial; that `max_steps` must be the integer 1 rather than a boolean, float, string, null or omission; and that denominator-grid checks are conditional on `n_tasks` being present, because a count denominator cannot be invented when it is absent.

**Reversal.** Any relaxation of discovered-locator canonicalization or operator-contract exactness after a real publication exists requires a new dated entry and exact weakening of the publication documentation.

## D030 (2026-12-07): amended fixed-artifact hidden-state Phi pilot, frozen before model inference

Written before any hidden-state model inference governed by this entry. This is the amended implementation decision for the round-25 draft pilot and its adversarial critique. It is a new bounded protocol, not a reinterpretation of D016 and not H1 evidence. No model outcome was inspected or used to choose any endpoint, gate, comparator, parser, sample, threshold or stopping rule.

**Decision.** `docs/VNEXT-HIDDEN-PILOT.md` freezes a single-arm fixed-artifact pilot of the pinned public Phi GGUF under `llama-cpp-python` 0.3.38 on the already fixed 600-task hidden-reconciliation v0 evaluation suite. The protocol resolves the critique structurally before inference: the estimand is explicitly finite-suite rather than an unclear p-value population inference; exact McNemar and bootstrap values are descriptive only; strict serialization and reconstruction correctness are separate endpoints; positive separation requires predeclared absolute pass and fixed-margin gates; the label is downgraded to comparison against exactly `explicit_lookup` and `naive_latest`; hard-stop interruption is permanently incomplete with no resume loophole; cache identity is bound to serving configuration; the repeat audit has machine-checkable fresh-server/no-cache provenance; exact context preflight, health prompts, generation order, strict JSON semantics, environment fingerprinting, disk/memory limits and effort categories are fixed.

**Important boundary.** Even `FIXED_SUITE_COMPARATOR_SEPARATION_STABLE` means only that this exact quantized artifact, engine fingerprint, prompt contract and first-draw cache cleared the finite-suite gates against those two named deterministic comparators. It is not general hidden-state reasoning evidence, external financial validity, a model ranking, or a reversal of D016. `SEPARATION_NOT_OBSERVED_FIXED_ARTIFACT` is absence of this registered separation, not evidence of absence of model ability. The repeat audit is a coarse stability screen, not proof of determinism.

**Implementation constraint.** Implementation tests before inference may use only mock runners and synthetic stored examples. The pre-inference harness must be committed before the pinned Phi weights are downloaded for the measurement or any hidden-state prompt is tokenized/generated. If context, memory, disk, transport, time or CPU budgets fail, the exact registered infeasible/incomplete outcome is preserved rather than patched post hoc.

**Reversal.** After the first governed evaluation inference, any change to model, prompt, parser, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit or outcome-label program makes the affected result post hoc. A future new protocol may supersede the scientific picture but cannot alter what this frozen artifact measured or failed to measure.


## D031 (2026-12-07): D030 Phi pilot incomplete under the frozen CPU hard stop; no accuracy evidence

Written after the registered D030 generation driver stopped. This entry records the outcome and operational limitations only. It changes no protocol text, seed, task, comparator, parser, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit or outcome-label program.

**What ran.** The pinned public GGUF was downloaded from the frozen revision and its SHA-256 matched. Tokenizer-only preflight passed with zero generated tokens and zero failing context rows. The eval server launched with an empty configuration-bound cache. The three fixed health calls completed in 145.9261 wall seconds, below the frozen 180-second early-abort threshold. Ordered eval generation then preserved 402 of 600 first completions before the driver wrote `generation CPU budget exhausted`. Driver elapsed generation wall was 11564.676925 seconds; observed server generation CPU including health was 41457.7900 seconds against the 41,400 CPU-second hard stop. The repeat audit did not begin.

**Outcome.** The permanent registered outcome is `INCOMPLETE_NO_MODEL_EVIDENCE`. The partial first completions, cache rows, server logs and launch manifests are preserved exactly as raw incomplete-run evidence. No accuracy scorer ran; no strict-parse rate, correctness rate, comparator difference or repeat-stability claim exists. Missing generations may not be resumed or completed under D030.

**Interpretation boundary.** This is an operational feasibility outcome for the exact quantized CPU/llama.cpp serving fingerprint and frozen hard budgets on the shared VM. It is not evidence that Phi or language models cannot perform hidden-state reconstruction, not a comparator result, not H1 evidence, not external financial validity, and not a reversal of D016 or C18.

**Operational limitations recorded.** The frozen incomplete-summary cost block is sparse, so exact consolidated effort is supplied by `operations_effort.json`, `final_checks.json` and the implementation report rather than by editing the registered outcome. The CPU cap was implemented as a post-response check around indivisible generations: immediately before the terminal response the observed server CPU sum was 41,334.34 seconds; the position-402 response added 123.45 seconds, so the terminal total was 41,457.79 seconds, 57.79 over the nominal 41,400-second cap. The frozen driver then stopped before appending that cap-crossing row to `completions_eval.jsonl`. The row remains in the raw server/cache logs, was never scored or rescued, and causes the supplementary audit's exact row-count check to fail (`server_rows=406`, health plus eval completion rows `405`). That failure is a preserved hard-stop accounting limitation, not hidden or repaired post hoc. Post-freeze code review also found two latent harness defects that were not exercised here: the explicit-only outcome-label branch does not explicitly require the naive-latest margin to fail when a non-comparator absolute gate already failed, and the incomplete-validation conjunction would reject a hypothetical eval-complete/repeat-incomplete artifact. Because no scoring ran and this run stopped before 600 eval completions, neither defect affects the preserved outcome; they are left unpatched in the frozen D030 chain and must be repaired only in a successor protocol.

**Reversal.** None for this artifact. A future measurement can supersede the operational picture only through a newly frozen protocol and fresh first-completion evidence.

## D032 (2026-12-07): canonical stub artifact lock-metadata refresh; no measurement change

Written after the D030 pilot postprocessing test bundle exposed a stale lock hash in the pre-existing regenerable stub artifact. This entry covers artifact provenance mechanics only. It changes no seed, task, control, gate, endpoint, scorer, H1 rule, cost profile, prompt text, measured outcome, raw model completion, leaderboard row, interval or model card.

**Decision.** D030's reproducible local-inference environment added the exact optional `llama-cpp-python==0.3.38` dependency to `uv.lock`, necessarily changing the lock-file hash. The committed stub artifact is explicitly regenerable and its gate instructs regeneration when that hash changes. The exact recorded stub configuration was rerun into `/tmp/d030-stub-regen`; `scripts.check_determinism.compare` returned true, with identical file set, byte-identical model cards, identical run configuration modulo runtime keys, and byte-identical report/certificate/intervals modulo generated timestamps. Only `artifacts/2026-12-05T194050-stub-seed7-steps1/runconfig.json`'s `uv_lock_sha256` runtime metadata field was therefore updated to the current lock hash `cb46317a8e39a6b20077244577d15fcb0b3eb9b0acbcf4b9786dd141d25fda62`. The original run id and generating git revision were not rewritten.

**Reversal.** If a future dependency change alters any non-runtime artifact byte, the artifact must be regenerated as a new dated artifact and the difference disclosed; a metadata-only refresh is valid only after the exact regeneration comparison passes.

## D033 (2026-12-07): D030 corrective validation/provenance repairs; no measurement rescue

Written after independent round-27 adversarial verification of the incomplete D030 pilot. This entry covers validation, provenance, documentation and successor-harness correctness only. It changes no D030 protocol text, seed, task, comparator, prompt, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit, raw completion byte, raw server-log byte, raw cache byte, or the terminal `INCOMPLETE_NO_MODEL_EVIDENCE` outcome. No completion was accuracy-scored and no missing generation was resumed.

**Decisions.**

1. The incomplete artifact's generated summary cost block may be reconstructed from preserved operational artifacts, with the same outcome label and `accuracy_scored: false`, because the original sparse block omitted the frozen health/eval/repeat/cache-hit/download/scoring/validation categories. The reconstruction is corrective provenance, not new measurement evidence. Local loopback byte totals that were never instrumented are reported as unknown/null rather than invented.
2. Incomplete validation and the supplementary audit are portable and terminal-row aware. The exact row-order check now distinguishes mirrored completion evidence from the single cap-crossing position-402 response preserved only in server/cache logs. That classification does not erase the hard-stop deviation: protocol exactness still fails because observed generation CPU was 41,457.790000000015 seconds against the 41,400-second cap, an excess of 57.790000000015425 seconds. Artifact integrity and protocol exactness are reported separately; neither is rewritten as accuracy evidence.
3. The generated card must carry the validation/audit failure context, exact row distinction and CPU excess beside the outcome. A card that reports only a shallow validation pass is insufficient disclosure.
4. The absent pre-download disk measurement and absent pre-inference mock-test log cannot truthfully be recreated after the fact. Corrective provenance artifacts therefore state that the direct measurements are unavailable and unrecoverable post hoc; no historical timestamp or byte count is fabricated. Successor scripts now write a direct pre-download disk artifact and a timestamped mock-test log that records whether weights were already present.
5. Latent successor-harness defects are repaired outside the frozen measurement chain: `EXPLICIT_LOOKUP_SEPARATION_ONLY` now requires the naive-latest margin gate to fail; incomplete validation accepts an eval-complete/repeat-incomplete artifact; `FORMAT_LIMITED` includes the lenient-label-recompute trigger; and completed scoring carries the previously committed independent-Bernoulli power table labelled planning-only. These repairs are post hoc for D030 and create no measurement. Any future use requires a newly frozen successor protocol and fresh first-completion evidence.
6. The final whitespace check must compare the branch/worktree with the merge-base of `origin/main` and `HEAD`; the prior bare `git diff --check` invocation was meaningless for a clean committed tree. Trailing whitespace corrections are non-scientific validation repairs.

**Reversal.** None for the D030 artifact. These corrections must not be cited as improving the scientific outcome: the run remains permanently incomplete with no accuracy endpoint. A future measurement can supersede the operational picture only through a newly frozen protocol and fresh first-completion evidence.

## D034 (2026-12-07): amended bounded hidden-state fixed-artifact successor, frozen before model inference

Written before any model inference governed by this entry. This is a new protocol, not a repair, resumption, reinterpretation, or completion of D030. No D030 completion text, correctness outcome, lenient parse, finish reason, output-content diagnostic, or content-adjacent diagnostic was inspected or used. Only pre-enumerated operational facts—row counts, wall/CPU/token totals, prompt-token metadata, cap accounting, launch/cache metadata, hashes, artifact absences, and aggregate load/residual statistics—were used.

**Decision.** `docs/VNEXT-HIDDEN-PILOT-V1.md` freezes a single-arm fixed-artifact measurement lane for the pinned public Phi GGUF on the same 600-task hidden-reconciliation v0 suite, with a 64-token output cap, exact schema including `confidence`, opaque permuted generation rows, a stronger `consensus_amount_only` non-oracle comparator at 360/600, exact calibration/binning/missingness rules, mandatory scenario/severity/component breakdowns, independent audit rescoring, read-only validation, hash-chained evidence, artifact mutation gates, direct pre-download/pre-inference artifacts, complete raw/cache/log/dispatch/download/post-state manifest requirements, a separate cross-linked validation bundle, and exact indivisible-generation cap semantics.

**Critique amendments resolved structurally.** The freeze root is a two-phase non-circular topology: protocol+harness are committed at a clean freeze commit, mock outputs are written outside the repository, and an external `protocol_freeze.json` binds commit/file/test hashes without hashing itself. Hash chains are anchored to that root but are explicitly procedural tamper evidence rather than protection against a motivated pre-anchor operator. Generation input omits semantic task ids, suite positions, scenario, gold, severity, verifier output, and comparator output; order is a fixed keyed permutation. D030 quarantine is binding. Conservative heavy-tailed CPU accounting is part of the frozen go/no-go gate. Comparator labels explicitly say non-oracle; oracle dominance and cost/severity construct limitations are printed beside outcomes. Three seeds are strata, not replication.

**Feasibility boundary.** The frozen conservative screen is already negative at design time: all-64-token stress leaves only 1,760.9775 CPU-s inside the generation cap, while the registered adverse-load/tail/model-load screen totals 110,149.48775 CPU-s against the 100,800 CPU-s generation cap. Therefore the honest pre-registered expectation is the harness/feasibility fallback lane (`INFEASIBLE_ENVIRONMENT`) unless preflight evidence contradicts the fixed facts without any post-freeze relaxation. Exact negative feasibility is a valid result and no capability or incapacity claim.

**Reversal.** After the freeze commit, any change to model, prompt, parser, schema, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit, scoring, validation, or outcome-label program makes the affected result post hoc. A future new protocol may supersede the scientific picture but cannot alter what this frozen artifact measured or failed to measure.

## D035 (2026-12-07): D034 pre-inference feasibility fallback; zero model generation

Written after the final D034 freeze, mock-only harness validation, direct preflight, evidence sealing, and independent read-only validation. This entry records the outcome and provenance limitations only. It changes no frozen protocol text, model, prompt, parser, schema, comparator, sample, seed, endpoint, gate, stopping rule, cache identity, serving configuration, generation order, repeat audit, scoring rule, validation rule, or outcome-label program.

**What ran.** The governing freeze commit was `eed3b89f241624923fef23c8dda05c5e62d86a70`; the external freeze object copied byte-for-byte into evidence has SHA-256 `b84b21a5b9f1110a92777f66df6f17472ea0ce8c31b8a73b242aba0b2ddaafc3`. Mock-only tests passed with zero model inference. The pinned weight file already existed, was not downloaded or copied, and matched the registered byte count and SHA-256. Tokenizer-only preflight found zero context failures: maximum prompt tokens 1,416 and maximum prompt plus 64 completion budget 1,480 under `n_ctx=2048`; both output-contract witnesses were below the frozen token limit. Comparator counts and audit/reference agreement matched exactly, including `consensus_amount_only` 360/600 and audit agreement 600/600. Cache prestate was empty, generation inputs regenerated exactly, and semantic key/value scans passed.

**Outcome.** The frozen conservative heavy-tailed CPU screen is 110,149.48775 generation CPU-seconds against the 100,800-second hard cap, a negative margin of 9,349.48775 CPU-seconds. Preflight therefore wrote `INFEASIBLE_ENVIRONMENT`; generation was never authorized and zero health, evaluation, or repeat requests were dispatched. No completions, scoring, calibration, repeat audit, capability result, or incapacity result exists. The independent read-only validator passed all checks and its report is first-class evidence in the separately sealed validation bundle.

**Harness-freeze provenance.** Before the final freeze and before any generation, implementation review found pre-inference harness defects in the first successor commit: three required operational files were unclassified in the artifact manifest, the semantic value scan was coincidentally digit-sensitive rather than scenario/task-id-aware, deterministic comparator runtime was not measured, mock-test child CPU was undercounted, and the preflight/validator did not fully bind the passing mock-harness proof into the freeze root. Those defects were repaired in successor harness commits `51738d3e4106a682460c9b0752c67a6c512a4421` and `eed3b89f241624923fef23c8dda05c5e62d86a70`; only the latter governs the committed artifact. An earlier dry preflight artifact produced during that repair loop performed no generation and is not scientific evidence. This repair sequence is disclosed rather than represented as a single flawless first implementation.

**Interpretation boundary.** This is exact negative feasibility plus harness evidence on the shared 8-core/no-GPU VM. It is not evidence that Phi or language models cannot execute the task, not comparator separation, not H1 evidence, not external financial validity, not human/expert agreement, and not generator-population inference. The three suite seeds remain strata, not replication. Comparator labels are non-oracle; the deterministic oracle remains circular as validation and dominant by construction. Hash-chain anchoring and blinding are procedural, not cryptographic protection against a motivated pre-anchor operator. The D030 completion-content quarantine remained binding.

**Reversal.** None for this artifact. Any future measurement requires a new frozen protocol and fresh first-completion evidence; the failed conservative gate may not be relaxed post hoc to rescue D034.

## D036 (2026-12-08): post hoc D034 verifier-blocker repairs; prototype only, no measurement

Written after independent adversarial verification of the committed D034 fallback. This entry records structural successor-harness repairs and documentation narrowing only. It does not edit the frozen D034 protocol, does not amend or relax the conservative feasibility gate, does not resume generation, and creates no model completion, accuracy, calibration, repeat-stability, comparator-separation, capability, or incapacity evidence. The preserved D034 fallback artifact and its raw bytes are unchanged; its outcome remains `INFEASIBLE_ENVIRONMENT` with zero health, evaluation, and repeat generation requests.

**Defects accepted.** The frozen generation driver read eval-server CPU after `wait()` reaped the process, so eval CPU could be omitted from repeat-phase admission accounting. Aggregate measurement CPU and the absolute `t0` wall hard stop were not enforced across stages. Independent validation did not reparse/rescore the complete endpoint surface required by the frozen protocol, did not prove exact repeat ordering/slots or distinct process/session/cache behavior, accepted unrealistically sparse mock complete artifacts, used an internally wrong artifact expectation matrix, lacked recorded audit agreement over comparator outcomes/conformance cases, did not close exact cost accounting through final validation-bundle sealing, and did not cross-check raw wire-response preservation. These defects did not fabricate the fallback because no generation ran, but they invalidate any broader claim that the complete harness was validated or successor-ready.

**Post hoc repairs.** Successor prototype code now captures live/zombie process-tree CPU before reaping and carries the final observed server-tree CPU across eval/repeat transitions (with the disclosed OS limitation that a short-lived grandchild reaped between `/proc` samples is unobservable); starts servers in separate process groups; records launch exit status/time/final CPU; includes aggregate CPU and absolute wall caps in pre-dispatch and post-response terminal-row logic; extends cap checks to scoring, validation, and sealing; records exact wire-response SHA-256/byte counts at the server boundary and in driver/cache rows; implements audit-side strict/lenient parsing, schema, correctness components, calibration, severity, bootstrap, outcome labels, repeat arithmetic, comparator-outcome agreement, and conformance agreement in validation; validates exact repeat input/completion rows, slots, ordering, distinct sessions/processes, launch ordering, cache first-response preservation, dispatch ordering, and cap snapshots; corrects the fallback/generation/terminal/validation expectation matrix and evidence-class vocabulary; builds realistic synthetic complete mock artifacts through the primary scorer and mutation-tests semantic forgeries with refreshed chains and anchors; and adds post-seal cost sidecars plus an external cost-closure artifact whose accounting endpoint is final validation-bundle sealing.

**Status boundary.** These repairs are post hoc prototype/feasibility evidence only. They are not a D034 amendment and are not a new frozen measurement harness. The corrected validator intentionally fails the preserved legacy D034 artifact on missing successor-proof fields; that fail-closed result exposes the structural gaps and does not rewrite the original internally consistent zero-generation facts. Any future use requires a new decision entry, a new freeze/protocol generation, fresh mock evidence, and fresh first-completion evidence. No paid API, secret, GPU inference, model generation, or D030 completion content was used for these repairs.

**Reversal.** None for the preserved D034 artifact. A future frozen successor may supersede the harness picture only after pre-inference review shows that these repairs or their replacements satisfy the protocol before any model call.

## D037 (2026-12-07): severity construct separation and post hoc exposure sensitivity; no frozen-result rescue

Written after round-37 adversarial review exposed that finance-v1 used a static settlement `task.severity` while the same tasks require a state-derived `exposure_class` in the gold answer. This entry changes no seed, task bytes, stored completion, cost profile, prompt, verifier, H1 rule, frozen artifact byte, D030 artifact byte, or D034 artifact byte. It is a semantic boundary and evidence-labelling decision, not a new measurement.

**Decisions.**

1. Frozen finance-v1 has no retroactively unique severity semantics. `task.severity` can defensibly be read as a static exception-class baseline, while settlement `exposure_class` can defensibly be read as the contextual consequence band that a business-cost profile should price. The frozen protocol did not say which construct `K(severity)` was over. Because the exposure-aligned reversal was found after outcomes were known, neither construct may now be selected as the confirmatory finance-v1 label. The D016/H1 result remains exactly conditional on loss using the stored `task.severity` labels.
2. The exposure-aligned re-score is post hoc construct-fragility evidence only. It is computed deterministically from the stored seed-7 completion rows, with exact coverage, regenerated-state verification, paired bootstrap intervals, both H1 cost profiles, error-rate differences, rank-disagreement shares, and hash/seed provenance in `derived-artifacts/severity-construct-seed7/severity_construct.json`. It is not new inference, not a new H1 verdict, not evidence that H1 is true, and not a correction to the preserved frozen artifact.
3. The round-37 349/1000 settlement mismatch is exactly reproduced when mismatch is defined as a review-threshold-crossing mismatch: a strict scalar difference that crosses the LOW/MEDIUM versus HIGH/CRITICAL boundary controlling mandatory HITL. The generated evidence must also publish the full strict scalar mismatch count and cross-tab so the non-crossing MEDIUM/LOW differences are not hidden.
4. Forward benchmark versions must separate `event_class_severity` from `loss_severity`. `loss_severity` is the only input to `K(severity)` and must be frozen before outcomes are inspected. Where a cost profile is intended to price contextual business exposure, exposure-style tasks must derive `loss_severity` from state rather than from a static exception-class label. This forward design rule does not re-label finance-v1.

**Reversal.** None for frozen finance-v1 or its H1 outcome. A future benchmark may adopt a different explicit loss-severity mapping only before outcome inspection and must version the suite, artifact, and claim language accordingly. Any attempt to cite the exposure-aligned sensitivity as confirmatory H1 evidence is outside this decision.

## D038 (2026-12-09): HSR-micro v1 frozen protocol; pre-inference freeze before any benchmark inference

Written at the pre-inference freeze of the HSR-micro amended protocol (`docs/HSR-MICRO-V1.md`). This entry changes no seed, task byte, stored completion, cost profile, frozen artifact byte, D030 artifact byte, or D034 artifact byte. No benchmark inference has been run under HSR-micro.

**Decisions.**

1. The HSR-micro protocol is frozen before inference. The freeze commit SHA is recorded in an external `protocol_freeze.json` object outside the measurement tree; that object is a procedural anchor copy, not an independent immutable authority. After freeze, changes to the protocol are new dated decision entries and the measurement must label any deviation.
2. The estimand is strict printed-rule machine-contract execution on a narrow fixed synthetic artifact — finite fixed-artifact only, seeds are strata not replication. It is not general hidden-state reasoning and must not be cited as such.
3. The disclosed structural absence stands: the artifact contains zero multi-amendment chains, settlement-consensus failures, competing valid amendments, amendment-order conflicts, and adversarial beneficiary/reference alphabet tasks. This is disclosed in the protocol, the scorer's construct limitations, and any report.
4. Positive-outcome gates are conjunctive: strict correct count >= 126/180, strict schema valid >= 162/180, worst scenario family >= 1/18 correct, and separation from non-oracle comparators only. `evidence_oracle` is circular as truth validation. Validation failure maps to exactly `VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`.
5. Cost feasibility uses exactly one basis: separate prefill/decode CPU and wall coefficients from the recorded low-thread probe session, with disclosed heavy-tail uncertainty. CPU admission reserve is timeout*n_threads plus client allowance (1,260 CPU-s). The power analysis is retained as a planning artifact only and is not evidentiary.

**Reversal.** None retroactively. A future amendment requires a new dated entry before any outcome inspection affected by the amendment.

## D039 (2026-12-08): HSR-micro v1.1 corrective pre-inference freeze; zero round-41 generation bytes preserved

Written before any benchmark inference under the corrected HSR-micro harness. This entry transparently corrects and supersedes the harness/protocol defects found by independent round-41 verification without editing the frozen round-41 protocol history, evidence, or outcome. The round-41 artifact remains byte-for-byte preserved as `INSTRUMENT_INVALID` with zero health/eval/repeat generation requests, zero completion bytes, zero scored rows, and no capability or incapacity evidence. Because no outcome bytes existed, repair before a new inference freeze is legitimate pre-inference correction rather than post-outcome tuning.

**Date correction.** The D038 heading date `2026-12-09` is incorrect for the freeze commit timestamp `2026-12-08T00:29:47Z`. The heading is not rewritten; this entry is the only correction record. For provenance purposes D038 should be read as a decision written on 2026-12-08 unless independent evidence establishes otherwise.

**Defects corrected before the new freeze.**

1. Real preflight now treats beneficiary-overlap conformance rows as arithmetic vectors with no `text` key and independently recomputes them with audit-side arithmetic; parser/schema rows remain text rows. Validation independently recomputes the same vectors rather than trusting markers.
2. The latent suite-integrity key mismatch is corrected: preflight and validation use `eval_state_sha256`/`train_state_sha256`, and exact hash, zero-overlap, 180-unique, and zero-answer-key facts are explicit independent gates rather than merely computed fields.
3. Artifact lifecycle is exactly separated: preflight writes only immutable pre-inference artifacts, including `run_status_preinference.json`, `summary_preinference.json`, `operations_effort_preinference.json`, `evidence_anchors_preinference.json`, `artifact_manifest_preinference.json`, and `artifact_supermanifest_preinference.json`; postrun/final names are absent in terminal no-generation fallback evidence. Generation-phase mutable accounting is `operations_effort_working.json`; final postrun artifacts are written only in the postrun phase and never share mutable pre-inference filenames. The validator expectation matrix has exactly the terminal fallback and complete sealed shapes documented in the protocol, and validation requires exact artifact-manifest path coverage apart from the self/supermanifest fixed-point exclusions. In terminal fallback the immutable pre-inference supermanifest is the terminal evidence seal and validation-bundle sealing cross-links it, with postrun evidence-sealing cost exactly not-applicable/zero; in complete evidence validation-bundle sealing cross-links the final supermanifest.
4. Resource-cap constants and enforcement are aligned: preflight wall is 1,800 s, scoring/validation are 900 s each, final sealing/finalization is 600 s, and the correct phase-wall sum is 25,800 s with 3,000 s slack under the 28,800 s absolute cap. Tokenizer-only preflight uses the frozen two-thread serving constants even though it performs no forward evaluation. Preflight and validation recompute the conservative cost screen at the measured maximum prompt-token count rather than silently using only the 640-token planning envelope. The post-preflight 2 GiB disk-free gate is executable and independently validated rather than only recorded. The total measurement process-tree RSS tripwire is now polled alongside the server RSS tripwire rather than existing only as an unused constant; both remain polling tripwires, not hard containment. No cap was relaxed.
5. D030/D034 quarantine inventory is broadened to schema `d030-d034-quarantine-v2` across both measurement result directories according to the binding categories. The inventory uses filename classification, byte counts, and SHA-256 integrity hashes only; no quarantined semantic content, completion text, outcome, parse, finish reason, or diagnostic content is inspected.
6. Lenient-relabelling semantics are frozen before outcomes: the counterfactual lenient label replaces strict parse/schema/correctness, schema-valid count, and worst-family correct count with lenient counterparts, while strict repeat correctness changes remain the stability input. Lenient evidence never upgrades strict evidence.
7. Mock/adversarial tests now exercise the same conformance-audit helper used by real preflight, assert explicit suite-integrity gates, pin cap arithmetic/constant use, compare fallback and complete mock file shapes exactly to the validator expectation matrix, require broad D030/D034 inventory coverage, pin the disclosed lenient diagnostic semantics, and prove semantically consistent refreshed pre-inference manifests do not rescue corrupt integrity, overlap, quarantine, or weight-provenance evidence.
8. Weight provenance evidence now records exact repository, revision, filename, resolve URL, hash/bytes, retrieval mode, and license-identity verification boundary. Validation checks those recorded provenance facts exactly; the boundary that no local license file was available to hash is explicit rather than silently omitted.

**Scientific design retained.** Model, weights hash/bytes/revision, suite seeds/tasks/hashes, compact rendering, comparator ladder, strict schema/parser, positive gates, repeat derivation, request plan, no-resume rule, RAM/address-space enforcement boundary, cost basis, strict-negative outcome semantics, independent read-only validation, hash closure, supermanifest anchoring, and exact cost-closure duties are unchanged. This corrective amendment repairs executability, lifecycle coherence, gates, inventory scope, accounting constants, and diagnostic ambiguity only.

**Reversal.** None retroactively for round 41 or this corrective freeze. Any further change after the v1.1 freeze commit requires a new dated entry before any outcome inspection affected by that change and marks affected evidence post hoc.

## D040 (2026-12-08): HSR-micro v1.2 second corrective pre-inference freeze; zero generation still preserved

Written before any benchmark inference under the corrected HSR-micro harness. The first round-45 v1.1 corrective freeze commit `3e139f95f64ec2b1466ebc07dbe9b08fa9e1b9e3` was pushed and a tokenizer-only real preflight probe passed with zero health/eval/repeat requests, zero completion bytes, and zero scoring. That probe is nonterminal, cannot be resumed or scored as confirmatory evidence, and is not a capability result. Because zero generation/outcome bytes exist, further pre-inference repair remains legitimate rather than post-outcome tuning.

**Defects corrected after the v1.1 freeze and before any inference.** Artifact-manifest validation now requires exact terminal-shape path coverage apart from the active manifest/supermanifest fixed-point exclusions; the post-preflight 2 GiB disk-free gate is executable in preflight and independently validated; the total measurement process-tree RSS tripwire is actually polled alongside the server RSS tripwire at the frozen one-second interval rather than existing only as an unused constant; and mock mutation coverage includes a manifest missing required coverage. These are enforcement/closure corrections only. They relax no cap and change no model, suite, prompt, comparator, parser, endpoint, repeat derivation, request plan, or strict-negative outcome semantics.

**Status boundary.** Round-41 evidence remains byte-for-byte preserved as `INSTRUMENT_INVALID`. The nonterminal v1.1 preflight probe remains zero-inference executability evidence only. The v1.2 freeze supersedes the v1.1 harness for any future measurement but does not rewrite either prior artifact or claim a scientific outcome.

**Reversal.** None retroactively. Any further change after the v1.2 freeze commit requires a new dated entry before any outcome inspection affected by that change and marks affected evidence post hoc.

## D041 (2026-12-08): amended HSR v1.3 terminal analytic stop; zero inference

Written before any HSR v1.3 implementation or inference. This entry changes no seed, task byte, stored completion, frozen HSR-micro byte, D030 byte, D034 byte, cost profile, comparator vector, validation bundle, or prior outcome. It adds a zero-inference analytic terminal artifact only.

**Decision.** VM-local amended HSR v1.3 is terminally stopped as `STOP_UNDERPOWERED_BEFORE_INFERENCE`. The stop is arithmetic from the amended design's own represented counts and rules, not a model result:

1. ten zero/one-valid-amendment families contribute 150 rows where latest-of-valid and all-of-valid are identical;
2. all 15 `ordered_amount_chain` rows are oracle-equivalent under `consensus_latest_amendment` because absolute assignment makes the sequence-6 amount payload the final amount;
3. all 15 `mixed_amount_date_chain` rows fail exact-triple correctness because the amount amendment is never applied;
4. hence `consensus_latest_amendment` is correct on at least 165/180, `Cmax >= 165`, and `T = max(126, Cmax+18) >= 183 > 180`;
5. even the charitable `T=168` stress case has exact marginal planning power about 0.08 at `p=0.90`, below the design's 0.50 owner-power floor.

The executable artifact is `scripts/hsr_v13_terminal_power.py`; committed outputs are `derived-artifacts/hsr-v13-terminal/terminal_power.json` and `derived-artifacts/hsr-v13-terminal/terminal_power.md`; exact-head checks are `tests/test_hsr_v13_terminal_power.py`. The handoff note is `docs/HSR-V13-TERMINAL.md`.

**Evidence boundary.** HSR-micro and all prior evidence remain untouched and are cited, not overwritten or reinterpreted. No capability, incapacity, hidden-state reasoning, external-validity, or general comparator-sufficiency conclusion follows. Residual design defects are recorded only as implementation-readiness defects, not as an exhaustive correctness audit.

**Reversal.** None retroactively. Any future HSR work requires a new pre-inference design and decision process; weakening the margin, comparator, or exact-triple scoring after seeing this arithmetic would be post hoc and is not authorized by this entry.

## D042 (2026-12-08): frozen loss-severity schema v1; semantic correction only, no outcome inspection

Written before any outcome inspection under a suite adopting `lossbench.loss-severity.v1` or `finance-v2.loss-severity.v1`. This entry changes no seed, task byte, stored completion, prompt, verifier, cost profile, H1 rule, frozen H1 evidence byte, D030 evidence byte, D034 evidence byte, HSR evidence byte, sensitivity-artifact byte, or terminal-evidence byte. It is a non-measurement semantic freeze, not a generation, inference, scoring, or relabelling run.

**Decision.** `docs/LOSS-SEVERITY-V1.md` and `src/lossbench/severity_v1.py` freeze the explicit forward separation of `event_class_severity` from `loss_severity`. In future finance-v2 semantics, reconciliation and payment-repair loss severity are their exact frozen event-class mappings; settlement loss severity is the state-derived exposure band defined by the exact settlement rules in that document. Hidden-reconciliation/HSR severity remains descriptive unitless incorrect-mass weighting only and has no migration lane into financial `loss_severity`.

**Migration/provenance boundary.** Existing finance-v1/H1 evidence remains conditioned on stored `task.severity` exactly as frozen. No legacy row is rewritten or retroactively assigned the v1 construct. A corrected suite must use new versioned task identities before outcome inspection. The seed-7 exposure-aligned sensitivity remains post hoc construct-fragility evidence: it reverses the frozen loss ordering under both H1 cost profiles, is not confirmatory H1 evidence, and is not hidden by this forward correction.

**Regression requirement.** `tests/test_loss_severity_v1.py` pins the exact mappings, the settlement two-day boundary, the hidden-family no-migration rule, and the migration/provenance relationship to finance-v1/H1, D030, D034, HSR, and the reversal sensitivity. Any semantic change requires a new schema id and a dated decision entry before affected outcome inspection.

**Reversal.** None retroactively. This entry does not rescue or overturn H1, D030, D034, HSR-micro, or HSR v1.3. A future suite may supersede the construct only through fresh pre-outcome versioning and evidence.

## D043 (2026-12-09): real-artifact hash/file manifest gate; additive integrity metadata, no measurement change

Written before any new finance-v2 measurement and as a non-measurement integrity correction. This entry changes no seed, task byte, prompt, verifier, cost profile, completion, server-call record, report, certificate, model card, log, validity annex, leaderboard, interval, H1 verdict, frozen evidence byte, or prior outcome. It adds integrity metadata and enforcement only.

**Decision.** Every committed real-inference run directory carries `artifact_manifest.json` in schema `lossbench.artifact-manifest.v1`. The manifest binds the exact regular-file set, byte counts and SHA-256 of every committed evidence file in that directory, including `server_calls.jsonl`, `completions.jsonl`, model cards, reports, certificates, logs, `format_audit.json`, `h1_validity.json`, intervals, leaderboard and runconfig. New real runs write an initial manifest for the files `full_run` itself emits; external annexes added later require an explicit manifest rewrite before commit. `make artifact-check` verifies the manifest before replay and fails closed on absence, malformed schema, omission, mutation, byte-count mismatch, hash mismatch, an unmanifested regular file, or a non-regular/symlink path.

**Fixed-point and ledger boundary.** A manifest cannot contain its own hash. In a git checkout the gate therefore compares `artifact_manifest.json` byte-for-byte with its HEAD blob; outside git it can verify internal consistency only, and that weaker mode is printed rather than hidden. `workload.duckdb` and `workload.duckdb.wal` remain gitignored binary runtime ledgers outside committed manifest coverage, exactly as the manifest's coverage contract states. The manifest is hash/file tamper evidence, not a cryptographic signature and not proof of endpoint identity or scientific validity.

**Regression requirement.** `tests/test_real_artifact_manifest.py` mutates only temporary copies. It covers server-call, model-card, report, certificate, log, annex, leaderboard, interval and runconfig mutation; server-call omission; extra-file injection; missing manifest; fail-before-replay behavior; and a consistently rewritten manifest caught by the git HEAD anchor. No finance-v2 evidence is fabricated and no frozen measurement outcome is altered.

**Reversal.** None retroactively. A future artifact format may supersede this schema only through a new dated entry; weakening fail-closed coverage after observing a mutation would be post hoc and is not authorized by this entry.

## D044 (2026-12-09): HSR frozen-closure correction; extension dispatch outside frozen bytes

Written after the PR #53/#54 governance collision was discovered and before any inference under this correction. This entry changes no seed, task byte, prompt, completion, server-call record, scorer, comparator, cost profile, evidence byte, H1 verdict, or prior measurement outcome. It records a frozen-closure repair and a future fail-closed governance rule.

**Decision.**

1. `src/lossbench/eval/harness.py` is restored to the exact HSR-micro r45 frozen closure bytes: 16,400 bytes, SHA-256 `d4b58448ca31d1d6a3cf798aa0e22a1ad864055a21687f640a9e230e90e9a8ae`. PR #53 (`c503fcf7b3c96d2b7997ac26aa6be9a666f43c61`) had changed those bytes to SHA-256 `dfa03ebccfd6731e927f9bcf6a117243392904b3afce17c8b03dd98665c5ab0b`. That divergence postdated the committed r45 evidence: generation status was completed at `2026-12-08T02:34:08Z`, the evidence commit was `a84589c17dbe95e7498e4cb4c2340b2ef75e999c` at `2026-12-08T03:22:12Z`, and PR #53 merged at `2026-12-09T15:15:12Z`. No HSR measurement inference is recorded as having run under the divergent bytes, so the affected-measurement status is `no_measurement_executed_under_divergence`; because the exact frozen bytes are restored, there is no active divergence declaration.
2. The extension-dispatch behavior added by PR #53 is preserved outside the frozen closure. `lossbench.extensions` now installs explicitly registered non-shipped verifier callables as attributes of one process-local synthetic module and points the frozen harness's existing mutable verifier-module table at that module only for registered names. Shipped finance-v1 verifier names continue through the harness's original lazy-import dispatch while their shipped implementations are registered. An explicit `replace=True` of a shipped verifier is bridged only while that replacement is active; restoring the shipped implementation restores the original table entry. The frozen harness file is not edited for this integration, and `protocol_freeze.json` is not edited.
3. `docs/post-freeze-divergences.json` freezes schema `lossbench.post-freeze-divergence-registry.v1` and is empty at this correction. Any future byte drift in the frozen closure must carry an active entry binding the exact frozen and current SHA-256 values, positive merged-PR number, non-empty rationale, existing dated decision heading, and affected measurement status. Undeclared drift, wrong hashes, wrong or missing decision metadata, malformed registries, duplicate/stale declarations, missing frozen files, or declarations attached to exact frozen bytes fail closed.

**Regression requirement.** `tests/test_frozen_harness_bytes.py` mutates only temporary fixture copies. It covers undeclared drift, a correctly declared divergence, wrong current/frozen hashes, wrong decision id/pull-request/measurement-status metadata, and stale declarations on exact bytes. Extension collision tests must additionally pin that shipped verifier dispatch starts on the original lazy path, explicit replacement is process-local, replacement removal cannot resurrect ownership, and restoring the shipped implementation restores the original dispatch table entry.

**Reversal.** None retroactively. A future post-freeze divergence can exist only through the registry and a dated decision before affected measurement use; weakening this gate after observing drift would be post hoc and is not authorized by this entry.

## D045 (2026-12-09): sourced per-band USD back-office cost profile; descriptive stakes only

Written before any finance-v2 outcome exists and before any registered-run pre-registration adopts this profile. This entry changes no seed, task byte, prompt, verifier, completion, cost profile already in `src/lossbench/costs/profiles/`, H1 rule, frozen evidence byte, or published measurement outcome.

**Decision.** `usd_back_office_v1` maps LOW to the registry entry `false_positive_review`, MEDIUM to `chargeback`, HIGH to `misposted_ach`, and CRITICAL to `settlement_failure`. LOW is the analyst cost of reviewing one case; MEDIUM is a fee-level payment incident; HIGH is the average-ACH-credit anchor for a misposted credit; CRITICAL is principal exposure of a failed settlement leg. `usd_back_office_v1_low` and `usd_back_office_v1_high` use the same entries' registry low and high endpoints. The shipped relative H1 profiles named in D002 are unchanged and remain the only H1 loss profiles.

**Use boundary.** The USD profile prices operational loss for user-facing stakes and is descriptive for the existing seed-7 record. It is not H1 evidence, does not make the lookup/model comparison eligible under D002, and does not revise the frozen stored-severity construct. For a future registered finance-v2 run it is intended to be frozen as a secondary metric before outcome inspection; until that pre-registration exists, no confirmatory USD claim exists. The exposure-aligned settlement block in the stakes artifact is post hoc construct sensitivity under D037, not a severity correction.

**Regression requirement.** `tests/test_usd_profile.py` requires every band to name an existing sourced registry entry, requires monotonic band costs, verifies the YAML values against the registry range endpoints, and proves the shipped relative profile list is unchanged. `tests/test_stakes_usd.py` requires byte-exact regeneration of the derived stakes artifact and binds the README dollar figure to the JSON field.

**Reversal.** A band-to-entry change after any finance-v2 outcome is seen is post hoc and must be marked as such wherever used. Before outcome inspection it may be changed only by a new dated decision entry; silently editing the mapping is not authorized.

## D046 (2026-12-09): metric version 2 for new runs; v1 replay semantics preserved

Written as a scoring-semantics version decision. This entry changes no seed, task byte, prompt, verifier, cost profile, stored completion, frozen evidence byte, H1 rule, or historical artifact. It does not re-score the committed seed-7 artifact as a new measurement and does not alter what its stored numbers meant under the scorer in force when they were written.

**Decision.** New `full_run` executions write `metric_version: 2`. Under version 2, headline severity-weighted loss and paired loss differences are mean loss per trial rather than the version-1 total over trials; paired comparisons fail loudly unless every arm has the same tasks in the same order and complete same-sample trial coverage; report output includes cost-ratio ranking stability alongside the actual per-arm error/severity sensitivity curves. Version 1 remains executable through `--metric-version 1` solely for replay and compatibility. Absence of `metric_version` in a historical run configuration means version 1. `scripts/check_artifact.py` passes the recorded version, defaulting to 1 when absent, so a committed version-1 real artifact is replayed with version-1 semantics and is never regenerated.

**Boundary.** This is not a new H1 estimand and does not make a single-seed or single-trial roster more replicable than it is. TPS version 2 is mean-per-step for the same length-invariance reason; TPS version 1 sum-over-steps remains available only as replay-compatible semantics. A retry-assisted run remains outside pass@1 and H1 evidence regardless of metric version.

**Reversal.** None retroactively. Any future scoring change must use a new `metric_version`, preserve replay behavior for prior versions, and be recorded before affected outcome inspection. Reinterpreting a version-1 artifact as if it had been produced under version 2 is prohibited.

## D047 (2026-12-09): exact mypy exemption restoration and type-only audit prototype repair

Written before the type-only edit it authorizes and after the wave-1 exemption defect was identified. This entry changes no seed, task byte, prompt, verifier, cost profile, stored completion, frozen HSR byte, D030 byte, D034 byte, measurement outcome, calibration value, or artifact. It does not make the D036 audit prototype a frozen measurement harness and does not authorize any model inference.

**Decision.** The mypy `ignore_errors` override list must equal exactly the `src/lossbench` modules that both appear in the HSR r45 freeze record and still match their frozen bytes, as `tests/test_typing_scope.py` asserts. `src/lossbench/vnext/audit_verifier_v1.py` is not in that byte-matching frozen set and therefore must not be added to the exemption list. The exact mypy findings in that file were: line 319 unsupported subtraction involving `float | None` operands (three operator errors), and line 321 `abs()` receiving `float | Any | None`. The authorized repair is limited to type-preserving control flow inside the existing fixed ten-bin calibration loop: compute `mean_confidence`, `empirical_accuracy`, their difference, and the ECE contribution only in the branch where the bin count is nonzero; leave empty-bin values as `None` exactly as before. No numeric result, schema, output key, rounding, ordering, bin boundary, missing-data rule, or governance status may change.

**Boundary.** This is a post hoc prototype repair under the D036 boundary, not a D034 amendment, not a new frozen protocol, not validation evidence, and not measurement evidence. Any future use of the prototype still requires a new decision entry, a new freeze/protocol generation, fresh mock evidence, and fresh first-completion evidence. The byte-frozen HSR modules remain exempt and unedited.

**Reversal.** None for preserved frozen artifacts. If this control-flow edit changes any output behavior, the edit is unauthorized and must be reverted rather than absorbed. Any further semantic change to `audit_verifier_v1.py` requires its own dated decision before affected outcome inspection.

## D048 (2026-12-09): project and artifact naming

Written as a documentation/naming decision only. It changes no measurement, protocol, seed, artifact byte, scorer, claim status, or distribution outcome.

**Decision.** The repository, Python package, CLI, and public project name are `lossbench`. Dataset identifiers are `lossbench-finance-v1` for the existing finance suite and `lossbench-finance-v2` for any future registered successor. The historical design-spec filename `docs/superpowers/specs/2026-08-14-regretbench-design.md` is retained unchanged for provenance, with documentation treating `regretbench` as the historical design name rather than the current project name. No PyPI publication, Hugging Face publication, tag creation, namespace dispute, or external distribution decision is made by this entry.

**Boundary.** If a package or dataset namespace is occupied or requires a owner-level distribution choice, that choice remains open and must be made explicitly by the maintainer. This entry does not claim external adoption, publication, or availability of a live dataset/Space.

**Reversal.** None retroactively. A future renaming requires a dated maintainer decision before publication metadata or external references are changed.

## D049 (2026-12-09): H2H portability correction; frozen W2 control inputs and exact-rational risk estimation

Written after CI exposed byte-level H2H artifact differences on Ubuntu and macOS and before independent re-verification or merge of the corrected branch. This entry changes no stored model completion, seed, task, verifier, cost profile, H1 rule, frozen evidence byte, or prior measurement outcome. The related-work H2H remains a post hoc offline demonstration, not H1 evidence and not a new model measurement.

**Decision.** The W2 trained-local classifier outputs are committed as `experiments/related_work_h2h/results/w2_d003_frozen_inputs.json`, schema `lossbench.related-work-h2h-w2-inputs.v1`. Reproduction validates the frozen rows against regenerated seed-7 task identity, prompt hashes, error bits and train-seed severity bands; it never refits sklearn/liblinear classifiers. `experiments/related_work_h2h/freeze_w2_inputs.py` is a one-time pre-merge input-authoring command, not reproduction, and must not be rerun to repair a mismatch after outcomes are inspected.

The binary risk estimator used by both H2H workloads is replaced with an exact-rational multinomial naive-Bayes scorer over protocol-categorical features. Continuous confidence and token inputs are binned on fixed boundaries before estimation; inner folds use deterministic SHA-256 ordering; probabilities are exact `Fraction` values rounded onto the fixed millionths grid by integer arithmetic with deterministic half-even handling. This removes sklearn/liblinear training from the reproduction-critical risk path. The outer five-fold integer partition remains the pinned `StratifiedKFold` protocol, and downstream cost/bootstrap arithmetic remains ordinary scientific-computing arithmetic; the correction does not claim a machine-independent proof for every floating-point operation in those scoring layers.

**Boundary.** The W2 control rows are control-only inputs, not model evidence. The W2 artifact remains `incomplete_control_only`, with no routing surface. The correction is a portability/design correction to a post hoc demonstration artifact, not a rescue of any frozen measurement and not external-validity evidence.

**Regression requirement.** `tests/test_related_work_h2h.py` must pin the frozen-input schema completeness, exact-rational canonicalization, deterministic repeated `_fit_predict` output, control-only/no-routing boundary, artifact/paper consistency, matched-load budgets, and byte regeneration. `experiments/related_work_h2h/README.md` and `docs/LINEAGE.md` must state the frozen-input boundary and prohibit post-outcome reauthoring.

**Reversal.** None retroactively. A future risk-estimator, fold, feature, or frozen-input change requires a new dated decision before the affected artifact is represented as evidence. Reauthoring W2 rows after inspecting H2H outcomes is prohibited unless the prior artifact is explicitly marked superseded and non-evidence.

## D050 (2026-12-10): round-85 integrity integration; input contamination signatures, control-plane authentication boundary, and cost extraction provenance

Written after the independent acceptance of the round-85 integrity lanes and before the integrated branch validation completed. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, H1 rule, cost-registry numeric value, measurement outcome, or stopped/terminal HSR or finance-v2 artifact. It records the governance boundary for integrating already reviewed infrastructure corrections; it does not create inference evidence.

**Decision.**

1. The artifact-aware documentation correction is integrated as truth alignment only. The related-work routing row remains `tested-not-met`; the HSR-micro corrective artifacts remain `VALIDATION_FAILED_NO_CONFIRMATIONAL_RESULT`; no validation failure is repaired, rescored, resumed, or converted into capability or incapacity evidence.
2. Contamination signatures have distinct meanings: exact task signature, historical answer-inclusive content signature, gold-independent input signature, and descriptive template signature. Historical certificates and the historical meaning of `clean` are not rewritten or regraded. `derived-artifacts/contamination-input-only-seed7/contamination_input_only.json` is a post hoc structural audit of the already public synthetic seed pair, with zero inference and zero network access. Future certificates or measurement freezes that use input overlap must state the schema in force before outcome inspection.
3. The reference HTTP control plane uses constructor-injected bearer authentication and tenant authorization. Tenant decision, configuration, and ledger-event surfaces fail closed when no authenticator is injected, when a credential is absent/malformed/unknown, or when the authenticated tenant does not match the requested tenant. This is a local service-boundary correction only. It is not production-security evidence, external identity validation, redaction, ledger anchoring, operator evidence, or authorization to connect real payment systems.
4. `src/lossbench/costs/data/source_extractions.yaml` is the machine-readable provenance ledger for the numeric fields in `src/lossbench/costs/data/registry.yaml`. Registry numeric values are unchanged. A context-only citation, unreachable source, or owner order-of-magnitude assumption must not be represented as direct numeric extraction. The only direct source-field extraction currently recorded is the average ACH credit transfer value used for `misposted_ach.cost_typical`; the exact support classes are read from the sidecar, not from prose.
5. `make artifact-check` includes the byte-exact input-only contamination audit check because that derived artifact is committed reproduction evidence.

**Regression requirement.** `tests/test_contamination_input_only_audit.py` pins the audit artifact and its altered-gold/absent-gold controls; `tests/test_p2_08_server.py` pins fail-closed authentication, tenant authorization, malformed-token handling, constructor injection, and token non-disclosure; `tests/test_cost_source_provenance.py` pins offline sidecar/registry consistency and prohibits context-only provenance from being promoted to numeric support; `tests/test_doc_alignment.py` pins the public truth boundary. The generated decisions index is refreshed by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. A future semantic change to contamination signatures, control-plane authentication, artifact reproduction scope, or cost-provenance classifications requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing a failure would be post hoc and is not authorized by this entry.

## D051 (2026-12-10): corrected economic/replay ingress integration; rejected L3 original is not standalone evidence

Written after independent acceptance of corrected L3 successor `53b0182f6fb6932f112f86400afe00dfedb0129f` and before the final integrated branch validation completed. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-registry numeric value, measurement outcome, or stopped/terminal HSR or finance-v2 artifact. It records governance and provenance for an infrastructure correction only.

**Decision.**

1. The original L3 head `db7d85f09e9f0d25cb71b02b8e20881099a1c431` was independently rejected and is not accepted as a standalone lane result. The only accepted L3 state is the cumulative corrected-successor tree at `53b0182f6fb6932f112f86400afe00dfedb0129f`; because that successor is a narrow correction commit whose parent is the rejected original, provenance must always name the corrected successor rather than presenting the original as accepted.
2. Money-valued run, price, budget, replay, and cost-profile inputs must be finite nonnegative numbers at the module ingress boundaries implemented in `src/lossbench/economic.py`, `src/lossbench/run/pricing.py`, `src/lossbench/runners/budget.py`, and `src/lossbench/replay/simulator.py`. Infinity, NaN, negative values, booleans, and non-numeric objects are malformed inputs, not permissive accounting values.
3. Replay severity follows the engine contract in `src/lossbench/policy/severity.py`: no severity key remains the documented LOW default; a present valid string is stripped/case-normalized; a present malformed, non-string, empty, explicit-null, or unknown value is never priced as LOW. CLI trace ingress must preserve key presence so explicit null reaches that fail-closed path.
4. Replay's default perfect-review behavior is an explicit scenario assumption, not human-review evidence. `review_miss_rate` is a bounded scenario input for sensitivity analysis only and is never a measured human-review effectiveness estimate.

**Boundary.** This is implementation correctness and safety infrastructure. It creates no inference, human-label, production-security, operator, finance-v2, or external-validity evidence, and it does not rewrite historical replay artifacts. Existing artifacts remain interpreted under the semantics in force when written.

**Regression requirement.** `tests/test_economic_finite_inputs.py`, `tests/test_replay_severity_review.py`, `tests/test_p1_09_cli.py`, `tests/test_p2_02_replay.py`, `tests/test_engine_fail_closed.py`, and the paid-run/budget tests pin finite-input refusals, severity absence/malformation/normalization, explicit-null CLI ingress, review-miss-rate bounds, and preservation of historical perfect-review semantics as an explicitly labelled assumption.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to economic-scalar validation, replay severity resolution, review-miss semantics, or CLI ingress key preservation requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing a failure would be post hoc and is not authorized by this entry.

## D052 (2026-12-10): canonical review-cost semantics, degenerate deferral corrections, and zero-inference cost/risk replay

Written after the round-86 issue audit and before any evidentiary use of the new derived artifact. This entry changes no seed, task byte, prompt, verifier, stored completion, server-call record, frozen harness byte, cost-profile numeric value, H1 rule, leaderboard, interval, frozen evidence byte, or prior measurement outcome. It authorizes measurement-instrumentation corrections and post hoc replay only; it creates no inference, label, endpoint, or external-validity evidence.

**Decision.**

1. The serialized cost-profile field `escalate_cost` has exactly one meaning: `c_human`, the cost of one human review. New code reads it through the canonical accessor in `src/lossbench/costs/review.py`; no second review-cost constant is introduced. Cost-profile YAML prose may state this meaning, but numeric profile values and profile ids are unchanged.
2. Escalation/deferral edge cases are undefined rather than perfect. Empty inputs return no precision, recall, or Ask-F1 score plus counts. Precision is undefined when a policy escalates nothing; recall is undefined when no case requires escalation. Undefined values must never be rendered as 1.0 or used to reward a degenerate policy.
3. `risk_coverage_curve` implements the paper's cost-included loss: unreviewed errors realize their severity cost, every escalation pays `c_human` once, and imperfect review is represented only by an explicit bounded scenario parameter whose default zero is the visible perfect-review assumption. Curve rows decompose total loss into business loss and review cost.
4. `review-cost-semantics-v1` is a versioned sensitivity semantics for replay and future suites: an explicit `EXCEPTION` verdict on a clean reconciliation MATCH task is a false-positive review priced once at `c_human` instead of the task's LOW severity band; blank, unparseable, malformed, or non-answer output is not invented as a review; every other verifier-failed outcome retains `K(task.severity)`. This does not rewrite or reinterpret frozen finance-v1 leaderboard losses.
5. `derived-artifacts/cost-risk-replay-seed7/` is a deterministic post hoc stored-completion sensitivity artifact. It re-parses committed completion text and recomputes verifier outcomes with zero model calls. It is not a new measurement outcome, not a regrade of frozen evidence, and not evidence about human reviewers.
6. `derived-artifacts/dataset-composition-finance-v1/` is the generated domain-by-severity composition table for the train and eval splits. CRITICAL counts are suite exposure only. Because the committed seed-7 real-run replay has zero CRITICAL errors, the CRITICAL band is priced-in-theory but unexercised by those outcomes; composition alone must never be presented as outcome exercise.

**Regression requirement.** `tests/test_metrics.py` pins never-escalate, empty-input, escalate-everything, interior-optimum, zero-cost negative-control, and imperfect-review boundary behavior. `tests/test_cost_risk_replay.py` pins the single `c_human` accessor, false-positive/non-answer distinction, exact artifact claims, byte regeneration, cost-included curve identities, and refusal to impute missing stated risk. `tests/test_dataset_composition.py` pins exact split composition, the CRITICAL caveat, byte regeneration, and dataset-card rendering. `scripts/cost_risk_replay.py --check` and `scripts/dataset_composition.py --check` are the zero-inference reproduction gates.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to review-cost semantics, deferral edge semantics, coverage-cost accounting, or false-positive pricing requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing a failure would be post hoc and is not authorized by this entry.

## D053 (2026-12-10): bounded MinHash input near-duplicate audit; retirement of the inverted contamination alias

Written before integrating the contamination-monitor correction and after the public train/eval split had already been generated and measured under prior exact-signature audits. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, measurement outcome, or cost-registry numeric value. The MinHash audit is post hoc structural evidence about already public synthetic splits; it is not a frozen contamination protocol for a future model run. The explicitly regenerable stub artifact's certificate is regenerated in place under item 6; no verdict, overlap value, score, or interval in it changes.

**Decision.**

1. `lossbench-input-state-minhash-v1` is a stdlib MinHash measurement over canonical sorted compact JSON containing `domain` plus whitespace-normalised `initial_state`. It uses 5-character shingles, 128 independent universal-hash permutations, coefficient seed 11, and a near-duplicate threshold of 0.8. Prompt text, answer key, metadata, severity and difficulty are excluded deliberately: the repeated instruction block would dominate same-domain comparisons, and excluding the answer key is required to see copied inputs whose gold was altered or omitted. This is a deliberate reconciliation with, not a replacement for, LossBench exact task signatures.
2. `derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json` is the committed finite-split audit for train seed 101 at 500 tasks per domain and eval seed 7 at 1,000 tasks per domain. It is regenerated from committed code and input hashes, includes the nearest-neighbour similarity histogram, and bounds only this dataset boundary. A high similarity is not by itself proof of copying; a low count is not semantic decontamination or evidence about base-model pretraining.
3. Detector quality must be reported from explicit probes. Clean synthetic probes measure false fire; injected input copies perturbed by numeric jitter or partial paraphrase measure detection. A metadata-only copy is not evidence of robust detection. Raw detection rates are reported beside the false-fire rate rather than substituted for it.
4. The inverted `false_fire` compatibility key is retired from new `monitor_report` output. No historical artifact is regraded, and none is rewritten to erase the retired alias. The words false fire may appear only for an explicitly measured clean-probe rate, never as an alias for `clean`.
5. Future generated contamination certificates must name split sizes, seeds, the exact-signature method, the MinHash method, and the MinHash parameters for the suite they actually describe. MinHash output is descriptive certificate evidence, not a pass/fail rewrite of the historical `valid` exact-overlap criterion.
6. The committed stub artifact `artifacts/2026-12-05T194050-stub-seed7-steps1` is explicitly regenerable under the artifact gate's own regeneration instruction, and its regeneration workflow is established practice (D021 item 3, D030). Its exact recorded configuration was rerun under the corrected certificate code: leaderboard rows, intervals, model cards, report content, scores, the exact-overlap `valid` verdict, and every historical overlap value are unchanged; the only content difference is `contamination_certificate.json`, whose diff is purely additive (split sizes, method names, MinHash parameters, input overlap, the MinHash summary and its histogram for the suite that run actually scored). Only that file is replaced in place; the original run id, directory name, generating git revision, and all other files are not rewritten. The real-inference seed-7 artifact and its stored completions are untouched: its re-scored replay comparison does not compare certificates, and its historical certificate bytes are preserved.

**Regression requirement.** `tests/test_contamination_minhash.py` pins the algorithm parameters, canonicalization boundary, exact nearest-neighbour behavior, and nontrivial controls; `tests/test_contamination_minhash_audit.py` pins byte-exact regeneration and the committed artifact's claims; certificate tests pin split-size and parameter provenance. `make artifact-check` must include the byte-exact MinHash audit check. The generated decisions index is refreshed by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. A future canonicalization, parameter, certificate-semantics, or detector-control change requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing an unfavorable near-duplicate result would be post hoc and is not authorized by this entry.

## D054 (2026-12-10): oracle-free harness v1; schema recovery only, frozen corrective path preserved

Written before any run under the successor harness and after issue #17 identified the frozen corrective prompt's verifier-derived feedback path. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, measurement outcome, cost-profile numeric value, leaderboard, interval, or committed run artifact. It adds a versioned harness and records the regime boundary; it creates no inference, endpoint, model-behavior, or external-validity evidence.

**Decision.**

1. `src/lossbench/eval/oracle_free_harness.py` is `lossbench.eval.oracle-free.v1`, a successor harness rather than an edit to the HSR-frozen `src/lossbench/eval/harness.py`. The frozen harness remains byte-identical; its multi-step corrective path remains oracle-contaminated retry-assisted mode and is never clean single-shot, pass@1, or headline-regime evidence.
2. `OracleFreeEvalHarness(max_steps=1)` produces the `single_shot` regime. `max_steps>1` produces `schema_recovery`, in which the only model-visible recovery signal is a published output-contract failure: empty/non-parseable content, a missing or undeclared field, an invalid declared value, or an invalid primitive field type. A contract-valid completion is scored once; a domain-verifier failure is final and is not disclosed to the model.
3. `harness_metadata(max_steps)` is the provenance surface future runconfig, leaderboard, card, and report writers use to stamp `harness_id`, `harness_revision`, `harness_version`, `max_steps`, `task_regime`, `feedback_scope`, and `oracle_feedback`. `OracleFreeTrialResult` carries the same regime/steps/feedback-code facts, and every emitted `DecisionEvent` carries `harness_id` plus `harness_revision`.
4. The existing CLI and committed artifacts are not relabelled by this entry. A future run that selects `lossbench.eval.oracle-free.v1` must stamp its artifacts from `harness_metadata`; a replay remains a re-score, and no stored completion becomes evidence for behavior under this harness merely because the module exists.

**Regression requirement.** `tests/test_oracle_free_harness.py` pins schema-only recovery, the one-call stop after a contract-valid semantic miss, the absence of verifier/answer-key wording from generated recovery text, regime and harness stamps, summary compatibility, contract validation that never reads `task.gold`, fail-closed unknown domains, and single-shot non-retry behavior. `tests/test_retry_regime.py` and `tests/test_frozen_harness_bytes.py` pin the legacy labelling and frozen-byte boundary.

**Reversal.** None retroactively for frozen or committed measurement artifacts. A future feedback signal, output-contract meaning, domain set, or harness semantic change requires a new harness version and a dated decision before affected outcome inspection or evidentiary use. Sending a domain-verifier result to the model after this entry would be an oracle-contamination defect, not a compatible interpretation.

## D055 (2026-12-10): additive spec governance for identity, publication shape, and statistical qualification

Written as documentation and naming governance only. This entry changes no seed, task byte, prompt, verifier, scorer, cost profile, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, publication credential, or external Hub/Space state. It does not close an issue and does not assert external republication or adoption.

**Decision.**

1. Amendment A1 to `docs/superpowers/specs/2026-08-14-regretbench-design.md` is the canonical in-repository interpretation of D048 and D021 for identity and dataset shape. `regretbench` is historical provenance only; repository, package, CLI, and public project name are `lossbench`; `lossbench-eval` never shipped and is not a target; `caiotheodoro/lossbench-finance-v1` is the canonical existing finance-v1 dataset identifier; `lossbench-finance-v2` is reserved only for a future registered successor. This clarification does not rename any live external resource.
2. The corrected finance-v1 payload shape recorded in the amendment is one default config with `data/eval.jsonl` and `data/train.jsonl`: eval seed 7 at 1,000 tasks per domain (3,000 total) and train seed 101 at 500 tasks per domain (1,500 total), as committed in `derived-artifacts/dataset-composition-finance-v1/dataset_composition.json`. These are suite composition facts, not model outcomes. The stale prompt-v1 seed-777 pre-measurement revision is not citable as the current payload, and no corrected republication is claimed.
3. The decode contract is one JSON object per JSONL row: `initial_state` and `gold` are nested objects after the row parse and must not be passed through a second JSON decoder. This is a documentation correction consistent with the existing schema/exporter; it changes no schema byte.
4. In-repository links that intend the existing finance dataset must use `caiotheodoro/lossbench-finance-v1`. Reciprocal links in other repositories, live Hub metadata, and live Space YAML remain external owner/credential-gated state and are neither edited nor claimed by this entry.
5. Amendment A2 qualifies the statistical aspirations in spec sections 7.4 and 14. They are design requirements for future governed reports, not claims that the committed seed-7 artifact implements paired per-seed deltas, cross-seed confidence intervals, or variance envelopes. The existing interval artifact is `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/intervals.json` and is bounded to task-clustered bootstrap intervals within one generated suite seed.
6. This docs-only lane adds no implementation or test gate. A fail-closed regression gate for forbidden live naming and second-decode instructions remains separate integration work; its absence must not be represented as a completed gate.

**Boundary.** This entry authorizes only the additive spec amendments and cross-link rule recorded here. It does not authorize editing implementation code, frozen protocols, stored completions, result artifacts, README result claims, live external publication surfaces, or other repositories. The final #7 verification sweep is evidence collection, not license to rewrite files outside the lane.

**Reversal.** None retroactively. A future identity, dataset-shape, cross-link, or statistical-reporting change requires a new dated decision before affected publication or evidentiary use. A correction to an external Hub/Space surface additionally requires the owner-authorized publication path; no agent may fabricate that state.

## D056 (2026-12-10): token-cost naming, offline rate-source validation, and local-compute cost non-measurement

Written before evidentiary use of the pricing correction and with no model inference, paid endpoint call, live pricing lookup, new seed, new task byte, stored-completion rewrite, frozen-evidence edit, cost-registry numeric change, or measurement outcome. This is a schema and admission-control decision only.

**Decision.**

1. In newly emitted real-run leaderboard rows, `mean_token_cost_usd_per_task` means mean direct endpoint token spend per generated task under the run's evaluation protocol. It is never an unnormalized run total. It is not the benchmark's severity-weighted operational loss (`severity_weighted_loss`), and it is not the economic cost of local compute. New real-run rows must not emit the ambiguous `total_cost` key. Committed historical artifacts and their byte-faithful replays keep the legacy key because frozen evidence is immutable; the replay compatibility path is not a semantic endorsement of that name.
2. Numeric endpoint token rates require a caller-supplied source locator and ISO date through `--price-source MODEL=YYYY-MM-DD=SOURCE`. Validation is offline and syntactic/provenance completeness only: it does not fetch, verify, or depend on a live pricing API, and `rates_are_live_verified` is explicitly false. A missing price, a numeric price without matching source metadata, an invalid finite-nonnegative rate, or a simultaneous unmetered/priced basis is a refusal rather than a silent zero.
3. The existing measured localhost arms use unmetered endpoints, so no metered token price applies and new-schema `mean_token_cost_usd_per_task` is null/N-A rather than zero. That null is not a claim of zero-cost economic compute. No sourced local-compute cost rate exists in the repository, so local-compute cost is explicitly `not_measured_no_sourced_local_compute_rate`/`None`. This is a documented non-measurement, not a fabricated price and not satisfaction of any future registered run's price-every-model requirement. A future local-compute cost measurement needs independently sourced machine, energy, and time or rental rates before outcomes are inspected.
4. Runner construction and leaderboard emission are independent fail-loud boundaries. CLI admission alone is not trusted: an unknown unpriced model raises during runner construction unless unmetered is explicit, and leaderboard emission validates exact model coverage for a completed run, finite nonnegative priced `mean_token_cost_usd_per_task` (or the schema-declared unmetered null/N-A), per-model rate provenance entries, and absence of the ambiguous legacy key for the new schema. A budget-aborted partial artifact may omit never-completed model rows, but every emitted row still carries complete provenance and cost semantics.

**Boundary.** This entry creates no current-price evidence and does not alter completed artifacts, frozen completions, H1, operational-loss semantics, cost-profile provenance, or the finance-v1 result. The offline source string is an attestation recorded for audit; it is not represented as a verified live rate. Replay of a bare completions file without sibling cost provenance is refused unless the caller explicitly attests an unmetered endpoint; historical artifact directories with pre-schema endpoint metadata remain replayable in legacy form for reproduction only.

**Regression requirement.** `tests/test_pricing_fail_loud.py` pins unknown-model runner failure, missing rate-source refusal, emission-time provenance/coverage validation, removal of the ambiguous new-schema key, unmetered-cost N/A rather than numeric zero, and explicit local-compute non-measurement. `tests/test_paid_run_provenance.py` pins sourced scripted-fixture rates, `mean_token_cost_usd_per_task` row emission, replay reproduction, and endpoint provenance. `tests/test_economic_finite_inputs.py`, `tests/test_p3_01_leaderboard.py`, and the publication schema tests pin finite-input, loader, duplicate-key, and nonnegative-cost boundaries. The generated decisions index is refreshed by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to token-cost naming, source-attestation requirements, local-compute cost sourcing, replay compatibility, or emission validation requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing a failure would be post hoc and is not authorized by this entry.

## D057 (2026-12-10): pre-integration correction of the prompt-ladder replay gate and pairing schema

Written as an append-only correction to the unintegrated settlement-delta analysis lane after independent verification rejected head `415f6e6b5518049d2dbb8b65eb59e98ef7103a1e` for two implementation defects. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost profile, H1 rule, leaderboard, interval, frozen evidence byte, or prior measurement outcome. It authorizes only corrections to the lane's zero-inference replay-instrumentation code, its generated descriptive artifact schema, and their tests before integration. No new inference occurred or is authorized by this entry; stored completions and frozen evidence are untouched.

**Decision.**

1. `experiments.prompt_ladder_delta.run --check` must compare actual artifact bytes against encoded expected bytes. Text-mode universal-newline comparison is fail-open for a byte-regeneration gate and is not acceptable evidence of byte identity. The regression suite must prove both directions: a clean regenerated output passes and an LF-to-CRLF byte mutation fails.
2. The prompt-ladder artifact must not use the overbroad `identical_except_prompt` claim. Its machine-readable schema must name the exact positionally equality-checked pairing fields: `id`, `domain`, `initial_state`, `available_tools`, `policy_id`, `gold`, `severity`, `verifier`, `cost_model_ref`, `difficulty`, and `seed`. It must separately disclose that the derived `Task.signature` field differs under prompt v2 exactly as D013 records. This corrects terminology and schema scope only; it does not change the lane's factual pairing arithmetic, stored-input hashes, replay counts, intervals, or caveats.
3. The generated JSON and markdown outputs may be refreshed only by the lane generator after the code correction. They remain post hoc stored-completion replay artifacts: zero inference, single draws only, not registered measurements, not H1 evidence, and not the Wave-4 pre/post delta.

**Regression requirement.** `tests/test_prompt_ladder_delta.py` pins byte-encoded committed-artifact comparisons, a clean-check/pass and newline-mutation/fail probe, the exact checked-field list, the D013 signature-difference disclosure, and absence of the retired overbroad schema key. `python -m experiments.prompt_ladder_delta.run --check` remains the zero-inference artifact gate. The generated decisions index is refreshed only by `scripts/decisions_index.py`.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Weakening byte comparison back to newline-normalizing text comparison, restoring an unqualified suite-identity claim, or hiding the D013 signature distinction after observing an unfavorable verification result is not authorized. Any future semantic expansion of the pairing comparison requires a new dated decision before evidentiary use.

## D058 (2026-12-10): finance-v2 pre-registered contamination bounds and disjoint-entity generator design (prefreeze design surface, no implementation)

Written before any finance-v2 suite generation, freeze, smoke, model call, or measurement, and before any finance-v2 outcome exists to inspect. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, measurement outcome, or frozen evidence byte. It registers a design surface only; it implements nothing and measures nothing. The only measurements it cites are the already-public finance-v1 artifacts, quoted as motivation, never as finance-v2 evidence.

**Decision.**

1. `docs/FINANCE-V2-CONTAMINATION-DESIGN.md` is the registered prefreeze contamination design for finance-v2. Its bounds B1–B7 (zero exact and answer-inclusive input overlap; MinHash near-duplicate eval rate at most 0.01 aggregate and per domain at the unchanged `lossbench-input-state-minhash-v1` threshold 0.8; maximum eval-row nearest-neighbour similarity below 0.9; and zero cross-partition sharing of entity surface forms, template families, and reference namespaces by construction) are pre-registered acceptance values for a future finance-v2 train/eval split pair, evaluated at suite-build time before any model run. They may never be tuned to a result; a bound weakened after observing a failure is post hoc and is not authorized.
2. The registered verdict categories are exactly PASS / FAIL / INCONCLUSIVE, where INCONCLUSIVE is mandatory when the instrument's own numeric-jitter detection control falls below 0.9 of probes. A suite that does not PASS may not be registered for measurement use, and a FAIL is published as a FAIL.
3. The disjoint-entity generator design (partitioned entity vocabularies with at least 40 distinct surface forms per entity type per partition per domain, deterministic hash partitioning fixed before generation, held-out eval-only/train-only template families recorded per task, partition-specific reference namespaces, fail-closed construction-metadata verification) is the registered design contract for the future finance-v2 generator implementation lane. Amounts, currencies, value dates, tolerances, and severity mixes are deliberately not partitioned; the MinHash audit is the designated residual check for everything the construction invariants do not cover.
4. The remaining audit unit of record from the round-86 issue audit — the row-level nearest-neighbour inspection report — is assigned to the finance-v2 implementation lane as build-time work recomputed from pinned generator inputs. It is not produced by this entry.
5. This entry is not a finance-v2 freeze, not a generator implementation outcome, not an evaluation row, not a contamination verdict, and not measurement-readiness evidence. The finance-v2 prefreeze scaffold (`experiments/finance_v2/build_manifest.py`) and its owner-blank inputs are unchanged.

**Regression requirement.** This entry adds no code and no artifact; the documentation surface is pinned by `tests/test_finance_v2_contamination_design.py`, which binds the design document's existence, its registered bound values, its verdict categories, and its no-implementation boundary statements. The generated decisions index is refreshed by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively: nothing here is a measurement artifact. Any deviation from the registered bounds, verdict semantics, or generator-design invariants — including any instrument change — requires a new dated decision before the affected suite is generated or any outcome is inspected. Weakening a bound after observing an unfavorable contamination result would be post hoc and is not authorized by this entry.

## D059 (2026-12-10): pre-integration correction of the finance-v2 contamination-design partition specification and regression binding (no implementation)

Written as a pre-integration correction to the D058 lane after independent verification identified concrete design and regression-gate defects, and still before any finance-v2 suite generation, freeze, smoke, model call, measurement, or finance-v2 outcome exists to inspect. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, measurement outcome, or frozen evidence byte. It implements nothing and measures nothing.

**Decision.**

1. The circular and underspecified partition rule in the D058 design surface — a deterministic hash of an entity surface form “plus the suite role” — is corrected in `docs/FINANCE-V2-CONTAMINATION-DESIGN.md` to an exact role-independent keyed comparison. Under the corrected contract, the suite role being assigned is never an input to the keyed digest; fixed candidate pools are canonically ordered, paired, and compared by fixed keyed BLAKE2s-256 digests, with the lower digest in each unordered pair assigned to train, the higher digest assigned to eval, and equality failing closed. The same role-independent construction is specified for template families. This correction supplies a coherent generator-design contract only; it is not a generator implementation and authorizes no finance-v2 generation.
2. The registered acceptance values for B5 and B6 are unchanged: zero shared entity surface forms across the train/eval partition per domain, and zero shared template families across the train/eval partition per domain. No registered bound is weakened, no verdict category changes, and the correction is limited to making the already-registered disjointness design testable and non-circular.
3. This is a pre-integration correction only. It produces no finance-v2 suite, evaluation rows, contamination verdict, measurement readiness, or model outcome, and it does not close any implementation lane. Frozen evidence and stored completions are unchanged; no historical artifact is regraded or rewritten.
4. D058 remains append-only history. This entry does not rewrite the D058 decision text; it records the correction explicitly before integration and before outcome inspection.

**Regression requirement.** `tests/test_finance_v2_contamination_design.py` must bind the exact B5 and B6 registered table rows, including their zero-sharing acceptance values, rather than relying on generic substrings. A mutation that changes either value to permit sharing across the train/eval partition must fail the suite. The tests must also pin the role-independent keyed construction boundary. The generated decisions index is refreshed by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively: nothing here is a measurement artifact. Any future change to the keyed construction, candidate-pool canonicalization, orientation, registered bounds, verdict semantics, or instrument requires a new dated decision before the affected suite is generated or any outcome is inspected. Weakening a bound after observing an unfavorable contamination result would be post hoc and is not authorized by this entry.

## D060 (2026-12-10): finance-v2 prefreeze generator/build-audit implementation authorization and reconciliation-MATCH loss mapping

Written before any finance-v2 suite freeze, smoke, model call, evaluation row, measurement, or finance-v2 outcome exists to inspect. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, measurement outcome, or frozen evidence byte. It authorizes prefreeze generator and build-time contamination-audit machinery only; it does not register a suite, generate a registered suite, create a tag, publish anything, or establish measurement readiness.

**Decision.**

1. The finance-v2 implementation lane may implement the D058/D059 disjoint-entity generator design and build-time audit as zero-inference machinery. The implementation must keep the registered B1-B7 acceptance values unchanged, use exactly the PASS / FAIL / INCONCLUSIVE verdict taxonomy, produce the I1/I2/I3 instrument controls and row-level nearest-neighbour inspection report at build time, and fail closed rather than emitting measurement-registerable material when construction metadata, pinned inputs, or audit prerequisites are absent or inconsistent. FAIL and INCONCLUSIVE are terminal for measurement registration unless a later pre-outcome correction produces a new suite build that PASSes; neither may be reworded as decontamination.
2. The reconciliation `MATCH` no-event class is mapped to `LOW` loss severity for finance-v2 forward machinery. This is the only mapping the existing evidence permits: the shipped reconciliation comparator already represents the no-exception outcome with exposure/severity band `LOW`, and the review-cost semantics in D052 distinguish a false-positive review on a clean MATCH from the task's LOW severity band. No evidence supports a zero-valued or amount-sensitive reconciliation construct inside the existing four-band schema. This is a pre-outcome completion of the previously missing forward mapping, not a reinterpretation of finance-v1 stored rows and not a claim that LOW is calibrated zero loss.
3. The implementation may use fixed synthetic candidate pools, exact Unicode NFC/casefold/whitespace canonicalization, the D059 keyed BLAKE2s role-independent pair assignment, disjoint template families, partition-specific reference namespaces, and per-task generation metadata exactly as registered. None of those mechanisms may include the output role in a partition digest, and none may be tuned to outcomes because no finance-v2 outcomes exist.
4. This entry does not authorize weakening any bound after generation, omitting adverse audit output, inspecting model outcomes to select generator parameters, network or paid calls, inference, smoke on registered seeds, suite freeze, measurement registration, or publication.

**Regression requirement.** Focused tests must pin the MATCH-to-LOW mapping and its evidence boundary; exact canonicalization; rejection of odd, undersized, empty, duplicate, or equal-digest candidate pools; non-circular role-independent partitioning; disjoint entity/template/reference construction; B1-B7 fail-closed audit behavior including B3/B4 boundaries; mandatory INCONCLUSIVE instrument behavior; metadata omission failures; row-level nearest-neighbour report production; and the absence of model-inference/outcome dependencies. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively: nothing here is a measurement artifact and no frozen evidence is rewritten. Any future change to the MATCH mapping, schema semantics, partition construction, audit bounds, verdict taxonomy, or instrument requires a new dated decision before affected generation or outcome inspection. Weakening a bound after observing a failure is post hoc and is not authorized by this entry.

## D061 (2026-12-10): public USD registry interface and explicit prefreeze stakes input; no registration or measurement

Written before any finance-v2 suite freeze, smoke, model call, evaluation row, measurement, or finance-v2 outcome exists to inspect. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, measurement outcome, or frozen evidence byte. It completes a narrow interface/provenance gap in the D045 stakes artifact only; it is not a finance-v2 registration and authorizes no measurement.

**Decision.**

1. `lossbench.costs.registry` exposes `load_usd_profile(profile_id)` and `list_usd_profiles()` as the public API named by the stakes specification. The implementation remains in `lossbench.costs.usd`; the registry functions are delegation wrappers, and `list_cost_profiles()` remains restricted to the unchanged relative H1 profile family.
2. The finance-v2 prefreeze skeleton now explicitly carries the intended stakes user statement — “A payments-operations or reconciliation team deciding whether a model or rule should enter the exception queue” — and the intended `usd_back_office_v1` profile. The block is labelled `intended_prefreeze_input_not_registered`, and `measurement_readiness` remains `not_ready`. This records the input needed for a future pre-registration; it does not claim that the future registration has occurred.
3. No roster, revision, endpoint, provider price, budget cap, smoke sigma, seed, suite, or measurement unknown is filled. No model call, generation, freeze, upload, publication, or outcome inspection is authorized.
4. This entry does not rewrite D045 or the finance-v2 scaffold history; it is append-only integration documentation for the narrow public interface and explicit prefreeze input.

**Regression requirement.** `tests/test_usd_profile.py` must import and pin the required registry API while also pinning that `list_cost_profiles()` is unchanged. `tests/test_prereg_finance_v2_prefreeze.py` must pin the exact intended stakes block and continue to pin every owner unknown as blank and readiness as `not_ready`. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively: nothing here is a measurement artifact. Any future change to the intended user statement, USD profile identifier, registry API, or readiness boundary requires a new dated decision before affected registration, generation, or outcome inspection. Treating `intended_prefreeze_input_not_registered` as an actual registration would be a claims error and is not authorized by this entry.

## D062 (2026-12-11): finance-v2 contamination prefreeze design artifact, draft registration annex, and fail-closed evidence gate

Written before any finance-v2 suite freeze, smoke, model call, evaluation row, measurement, or finance-v2 outcome exists to inspect. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, measurement outcome, frozen evidence byte, or prior decision text. It authorizes additive zero-inference design/report machinery only; it is not a finance-v2 registration, freeze, contamination verdict, measurement-readiness finding, tag, publication, or model outcome.

**Decision.**

1. `experiments/finance_v2/contamination_prefreeze_design.json` is the machine-checkable prefreeze design-input artifact for the D058/D059/D060 contamination construction. It binds the entity/template partition surface forms and digests, reference namespaces, unchanged MinHash instrument parameters, B1-B7 acceptance inputs, instrument requirements, and the motivating finance-v1 structural audit values extracted from the committed finance-v1 artifact. Every owner-unknown or external input in that artifact — including roster, revisions, endpoint, prices, budget, smoke values, freeze decision, signed tag, owner approval, frozen suite manifest, build audit, nearest-neighbour report, run artifact, run certificate, run summary, and leaderboard paths — remains blank (`null`). Filling any of them now would invent evidence that does not exist.
2. `docs/FINANCE-V2-CONTAMINATION-PREFREEZE-REGISTRATION-DRAFT.md` is draft annex text only. It is explicitly not registered, not frozen, and not measured. A future finance-v2 freeze must complete its blank owner/registered inputs before freeze; the draft itself supplies no suite identity, tag, approval, artifact hash, run evidence, roster, price, budget, or measurement readiness.
3. `lossbench.contamination.finance_v2_prefreeze_gate` and `experiments/finance_v2/contamination_prefreeze_gate.py` implement the contamination evidence-linkage report. In the current tree its required result is `fail_closed_not_registered_not_measured`: the gate emits a blocking report rather than clearing contamination evidence while the real registered freeze artifact and run artifact do not exist. The gate performs zero inference and zero network access, uses structural/hash bindings only, and never parses leaderboard rows or model outputs. Even a future structurally satisfied report is contamination-linkage evidence only, not measurement readiness or a model outcome claim.
4. The future evidence interface must hash-bind the registered freeze artifact to the frozen suite manifest, PASSing build contamination audit, and row-level nearest-neighbour report; hash-bind the run artifact to the same frozen suite identity; require positive train/eval split sizes, zero exact input and answer-inclusive overlap, and unchanged MinHash method parameters in the run contamination certificate; and require nonblank owner approval, registration decision, and signed pre-registration tag inputs. Missing, malformed, inconsistent, FAIL, or INCONCLUSIVE evidence fails closed.
5. This entry does not weaken or change B1-B7, the PASS / FAIL / INCONCLUSIVE taxonomy, the frozen finance-v1 evidence, stored completions, cost numerics, schema bytes, harness bytes, or any terminal HSR boundary. No HSR v1.3 work is revived.

**Regression requirement.** Focused tests must pin byte-exact regeneration of the design artifact, exact contamination-bound inputs, blank owner/external fields, independent train/eval entity and template disjointness, extraction of the motivating finance-v1 evidence from its committed artifact, draft/decision not-registered boundaries, fail-closed behavior with absent or malformed evidence, structural hash-binding behavior of the future evidence interface, exit-code semantics, and the absence of leaderboard/model-output parsing. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively: nothing here is a measurement artifact and no frozen evidence is rewritten. Any future change to the machine-readable design inputs, evidence-interface contract, contamination bounds, instrument, verdict taxonomy, or not-registered boundary requires a new dated decision before affected generation, freeze, or outcome inspection. Treating the draft annex or a fail-closed report as registration, decontamination, measurement readiness, or a model outcome is a claims error and is not authorized by this entry.

## D063 (2026-12-11): issue #8 identity/spec consistency resolution

Written as documentation and naming governance only. This entry changes no seed, task byte, prompt, verifier, scorer, cost profile or cost numeric, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, publication credential, or external Hub/Space state. It does not close an external issue and does not assert external republication, reciprocal-link correction, adoption, or availability.

**Decision.**

1. The canonical public project identity remains `lossbench`; `regretbench` is historical provenance only. The canonical existing finance dataset identifier is `caiotheodoro/lossbench-finance-v1`. `lossbench-eval` never shipped and is not a dataset target. This restates D048 and D055 for the issue-8 consistency surface and does not make a new namespace or owner-level distribution decision.
2. Issue #8's requested seeds **777/101** and **400/domain** shape described the stale live pre-measurement snapshot then visible on the Hub. Those values are recorded in the spec only as historical snapshot facts. They are not the corrected payload target because D021 had already repaired publication shape to the measured D002 layout: eval seed 7 at 1,000 tasks per domain (3,000 rows), train seed 101 at 500 tasks per domain (1,500 rows), one default config. Presenting seed 777 at 400 per domain as canonical would contradict the measurement provenance and is prohibited.
3. The decode contract is one JSON object per JSONL line. After parsing that line once, `initial_state` and `gold` are nested objects/dicts and must not be passed through a second JSON decoder. The dataset card template, packaging README, and spec amendments are the canonical documentation surfaces for that contract; no schema byte changes.
4. The in-repository consistency surface comprises the spec amendment, dataset card row-format instructions, packaging README, publisher comments, demo Space YAML metadata, leaderboard Space publication wording, launch-blog link text, and live publication surfaces scanned for the never-shipped `lossbench-eval` identifier and second-decode instructions. External reciprocal links in other repositories and live Hub/Space metadata remain owner/credential-gated and are neither edited nor claimed here.
5. The regression surface is the focused documentation tests in `tests/test_identity_spec.py`, plus the updated card-section expectation in `tests/test_p1_18_hf.py`. These are grep/type-shape documentation gates, not measurement gates and not evidence about the live Hub.
6. The launch-blog correction is truth alignment only: it states the canonical existing dataset id, the stale live revision, and the owner/credential-gated republication boundary. It does not allege that the corrected payload is live.

**Boundary.** This lane is documentation/governance only. It does not edit frozen evidence, stored completions, frozen harness bytes, schemas, cost numerics, result artifacts, terminal HSR boundaries, other repositories, or live external publication state. It does not close externally gated publication work.

**Reversal.** None retroactively. A future identity, payload-shape, decode-contract, cross-link, or publication-status change requires a new dated decision before affected publication or evidentiary use. Correcting external Hub/Space or reciprocal-repository state additionally requires the owner-authorized publication path; no agent may fabricate that state.

## D064 (2026-12-11): same-sample metric contract for metric-version-2 leaderboard surfaces

Written as a scoring-contract and presentation-semantics decision. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, historical result artifact, measurement outcome, H1 rule, or claim status. It does not re-score the committed seed-7 artifact, does not reinterpret metric-version-1 evidence as metric-version-2 evidence, and does not close issue #14 or any downstream divergence/publication dependency.

**Decision.**

1. `metrics/definitions.md` freezes the shared comparison contract `lossbench-same-sample-metrics-v1` for newly written metric-version-2 surfaces: any accuracy-vs-loss comparison uses metrics over the same complete task-by-trial set; the admissible headline pair is `pass_k` reliability against `severity_weighted_loss_mean_per_trial`; `pass_at_1` is secondary first-trial descriptive evidence and is never the accuracy side of a divergence claim.
2. New metric-version-2 `full_run` leaderboard rows carry the explicit mean-loss field and `severity_weighted_loss_raw_sum` as secondary arithmetic provenance. The existing `severity_weighted_loss` key remains a compatibility alias for the mean under version 2. The raw sum is never the headline, ranking, rendered-card, or cross-run-comparable loss. Version-1 replay output remains historically shaped and is not given this metadata retroactively.
3. Metric-version-2 sensitivity losses are normalized by the same trial count where they represent repeated trials. Model cards and new publication tables label the mean-per-trial unit; the leaderboard Space labels it when contract metadata is present. The publication validator rejects missing or mutually incoherent version-2 contract metadata, mean fields, raw provenance, or trial counts.
4. The automated-divergence disclosure remains structurally incapable of emitting a per-pair claim. The same-sample contract is a necessary validity condition, not the paired significance and multiplicity machinery required for any future divergence claim.

**Boundary.** This lane is metric plumbing and documentation only. It uses no model inference and inspects no measurement outcome. Frozen historical artifacts remain byte-immutable. A stub pipeline artifact is smoke evidence only. The absence of a real metric-version-2 multi-trial measurement is unchanged; issue #14's downstream divergence-claim and Wave-4 dependencies remain open.

**Regression requirement.** `tests/test_same_sample_metric_contract.py` pins the flaky trial-1-only failure moving both `pass_k` and mean loss while `pass_at_1` stays fixed, the explicit row schema, sensitivity normalization, publication rendering/validation, and the definitions document. Existing metric-version tests continue to pin version-1 replay semantics and complete same-sample coverage rejection. `tests/test_p3_01_leaderboard.py` pins the Space schema behavior. The generated decisions index is refreshed only by `scripts/decisions_index.py`.

**Reversal.** None retroactively. Any future metric-semantics change must use a new metric version and a dated decision before affected outcome inspection. Relabelling a frozen version-1 artifact, dropping the complete-trial gate, using `pass_at_1` in a divergence claim, or presenting raw-sum provenance as headline loss after observing an unfavorable comparison is not authorized by this entry.

## D065 (2026-12-11): exact matrix enforcement for the same-sample metric contract

Written as a corrective enforcement interpretation before any new metric-version-2 measurement exists. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, historical result artifact, measurement outcome, H1 rule, claim status, or frozen evidence byte. It does not re-score any ledger, does not reinterpret metric-version-1 evidence, and does not close issue #14 or any downstream dependency.

**Decision.**

1. D046's "complete same-sample trial coverage" requirement and the D046/D064 task-major writer contract mean exact coverage, not merely equality of aggregate result count. For `trials = k`, a metric-version-2 arm's result task IDs must exactly equal `[task.id for task in tasks for _ in range(k)]` before paired comparisons are computed. Count-complete inputs with duplicated, missing, skewed, or permuted task coverage are malformed and must fail closed.
2. The `lossbench-same-sample-metrics-v1` metadata object is fixed-shape. Unknown keys are malformed; no optional extension field is available for a divergence accuracy metric or any other side channel. This is compatible with the specified contract because D064 fixed every contract key and registered no extension mechanism.
3. D064's regression-requirement sentence saying the then-existing metric-version tests pinned complete same-sample coverage rejection was inaccurate as implemented at that time: they pinned aggregate-count rejection, while count-preserving matrix defects were accepted. D064 remains append-only history and is not rewritten; this entry is the corrective record. Leaderboard and publication row validation remain arithmetic/schema enforcement only and are not represented as proof of trial-level matrix completeness, which aggregate rows do not contain.

**Boundary.** This lane is validation logic, regression coverage, and documentation/governance only. It uses no model inference and inspects no measurement outcome. Frozen artifacts, completions, seeds, protocols, harness bytes, and result ledgers remain byte-immutable. Stub output remains pipeline smoke evidence only.

**Regression requirement.** Focused metric-version tests must reject count-complete duplicated/missing/skewed matrices and permuted result order while retaining aggregate-count and cross-arm task-order tests. Contract tests must reject unknown metadata keys, including a `divergence_accuracy_metric: pass_at_1` side-channel probe. Space leaderboard tests must reject a raw-sum/trials value that does not reconstruct the mean, so removal of row arithmetic enforcement is caught there. The generated decisions index is refreshed only by `scripts/decisions_index.py`.

**Reversal.** None retroactively. A future weakening of exact matrix validation, addition of metadata extension keys, or representation of aggregate row arithmetic as trial-level coverage proof requires a new dated decision and a new metric version before affected outcome inspection.

## D066 (2026-12-11): legacy token-cost suppression in consumers and placeholder-rate removal

Written as a consumer-semantics and admission-control decision with no model inference, paid endpoint call, live pricing lookup by the implementation, new seed, new task byte, stored-completion rewrite, frozen-evidence edit, result-artifact byte edit, or measurement-outcome inspection. This entry concerns presentation and future emission only; it creates no price evidence and does not close the external pricing blocker.

**Decision.**

1. Immutable historical `total_cost` values are legacy internal accounting fields, not reportable endpoint token prices. Leaderboard consumers must never fallback-copy `total_cost` into `mean_token_cost_usd_per_task` or render it as a zero, free, or per-task price. When no complete schema-backed priced cost column exists, the consumer cost column is suppressed and the table states that token cost is not reported. Explicitly unmetered endpoints are N/A rather than free, but N/A is not a priced cost column.
2. New-schema `mean_token_cost_usd_per_task` remains reportable only when every model row carries the field and the D056 token-cost reporting schema supplies complete per-model source/date provenance. Mixed present/absent row shapes and mixed priced/unmetered row bases fail closed in the leaderboard consumer. This presentation rule changes no measurement arithmetic and gives no retroactive semantic meaning to frozen bytes.
3. The placeholder baseline registry must not carry invented numeric token prices. Baseline entries are unpriced unless a caller supplies a sourced rate through the run interface; the absence of a rate is unavailable information, never zero. The registry's placeholder model identities are not endpoint evidence.
4. Public rate evidence was probed without secrets or paid calls on 2026-12-11 at `https://opencode.ai/docs/zen/` (rendered as the OpenCode Console documentation). Its pricing table at that access date contained exact entries for `qwen3.6-plus` and `qwen3.8-max`, but no exact entries for `qwen3.7-plus` or `deepseek-v4-flash`; it is also a current rate sheet, not provenance for the historical run date. Because authoritative complete pricing for every model named in issue #20 remains unavailable, no numeric rates are imported into the repository. Future runs must use explicit caller-supplied source/date attestations or fail closed, and historical cost remains unavailable/suppressed.
5. Token/API spend and operational loss are separate quantities in schema and documentation. `mean_token_cost_usd_per_task` is direct endpoint API spend normalized per generated task under a run's trial configuration. `severity_weighted_loss` / `severity_weighted_loss_mean_per_trial` is the benchmark's severity-weighted operational-loss construct. Neither is the economic cost of local compute unless a future separately sourced measurement decision says so.

**Boundary.** This lane edits no frozen protocol, completion, seed, historical result artifact, measurement outcome, raw evidence, or cost-profile numeric value. It does not rerun an evaluation and does not close issue #20: complete sourced pricing for the historical evaluated roster remains absent, and any external republication is owner/credential gated.

**Regression requirement.** `tests/test_pricing_fail_loud.py` must pin unknown-model construction failure and schema/N-A behavior; `tests/test_p3_01_leaderboard.py` must pin that a legacy zero `total_cost` is neither copied nor displayed, mixed new-schema cost coverage or mixed priced/unmetered bases fail closed, and a complete sourced new-schema cost remains renderable; publication and model-card tests must pin explicit legacy-unavailable wording rather than misleading zero cost. `src/lossbench/schema.py` is inside the frozen harness closure and is not edited; the operative schema surface is the unfrozen `lossbench-token-cost-reporting-v1` object plus `metrics/definitions.md`. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to cost-column presentation, historical-cost suppression, source-attestation requirements, or local-compute cost semantics requires a new dated decision before affected outcome inspection or evidentiary use. Importing rates requires exact model coverage, a public or otherwise auditable source locator, an access/rate date, and a decision about whether the rates apply to the historical run date or only future runs.

## D067 (2026-12-11): oracle-free run integration and regime-stamped artifact admission

Written before any run, replay-validation use, publication validation use, or outcome inspection under the integrated harness selection machinery. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, frozen schema byte, historical artifact byte, measurement outcome, cost-profile numeric value, or claim status. It is machinery and admission-control governance only; it creates no inference, endpoint, model-behavior, human-label, external-review, or external-validity evidence.

**Decision.**

1. `lossbench.eval.oracle-free.v1` is the only harness a newly requested measurement configuration may select without naming a legacy reproduction mode. Its exact integer `max_steps=1` configuration is the sole clean, pass@1-eligible, headline-eligible task regime. Exact integer `max_steps>1` under the oracle-free harness is `schema_recovery`: recovery text may report only published output-contract/schema/tool-shape failure classes and malformed field names, never domain-verifier, gold, answer-key, correct-outcome, wrong-answer, or pass/fail information. A contract-valid semantic miss is final after one scored call.
2. The frozen `lossbench.eval.harness` remains byte-immutable. Its corrective multi-step mode is oracle-contaminated retry-assisted non-evidence for pass@1 and H1. It may be selected only through an explicit legacy/replay configuration for byte reproduction or re-scoring of immutable historical completions; that configuration is labelled legacy/oracle-contaminated in new replay metadata. Legacy artifacts that predate regime metadata remain under-stamped historical evidence and are not rewritten.
3. Newly generated runconfig, leaderboard document and rows, model cards, reports, interval metadata where the writer exposes metadata, replay metadata, and oracle-free `DecisionEvent.observed_outcome` provenance must carry the exact regime facts applicable to that surface: integer `max_steps`, `task_regime`, `harness_id`, `harness_revision`, `harness_version`, `feedback_scope`, boolean `oracle_feedback`, and pass@1 eligibility or non-eligibility. Event provenance uses additive keys inside `observed_outcome` because `src/lossbench/schema.py` is inside the frozen harness closure and is not edited.
4. Publication and leaderboard admission must fail closed on absent or mismatched regime provenance for any document represented as a current single-shot measurement, boolean or non-integer `max_steps`, float/integer type confusion, retry-assisted or schema-recovery rows presented as pass@1, oracle-feedback rows presented as pass@1, or a single-shot claim without exact integer `max_steps=1` and mutually matching regime/harness stamps. Historical under-stamped immutable artifacts may be replayed as legacy evidence but are not newly publishable as clean current measurements unless their original evidence independently satisfies the admission rule without rewriting.
5. Contract feedback may name malformed fields and declared-shape failure classes only. It must never read `task.gold`, invoke a domain verifier to construct feedback, disclose whether the verifier accepted or rejected an answer, or include verifier/answer-key/correctness wording. Static and dynamic tests are required for single-shot and schema-recovery prompt paths, including a contract-valid semantic miss stopping after exactly one model call.
6. Replay machinery validation under this lane is zero-inference machinery validation only. It is not a new measurement, does not inspect or create outcome evidence, and does not rewrite immutable artifact bytes.

**Regression requirement.** Focused tests must pin harness selection, exact regime propagation across runconfig/leaderboard/cards/report/event provenance, explicit legacy replay labeling, frozen-byte preservation, publication rejection of missing/mismatched/boolean/float/retry-passed-off-as-pass@1 metadata, absence of forbidden verifier/gold/correctness wording in model-visible recovery prompts, no gold/domain-verifier use in contract validation, and one-call termination of a contract-valid semantic miss. Existing cost and type strictness must remain intact. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future feedback signal, harness semantic, artifact-regime schema, or publication-admission change requires a new dated decision before affected outcome inspection or evidentiary use. Weakening these gates after observing a failure would be post hoc and is not authorized by this entry.

## D068 (2026-12-11): strict duplicate-free provenance encoding, completion-row admission, nested-stamp rejection, and exact raw-object output contract

Written before implementation or evidentiary use of the correction machinery it authorizes, and without any endpoint call, model inference, training, new seed, task byte, prompt byte, verifier byte, stored-completion rewrite, frozen-harness or frozen-schema edit, committed result-artifact byte edit, publication, or measurement-outcome inspection. This entry is admission-control and machinery governance only; it creates no model-behavior, human-label, external-review, or external-validity evidence and changes no claim status.

**Decision.**

1. When a completion-carrying artifact is presented as stamped current pass@1/H1 evidence, every completion row carrying that run's call provenance must match the exact run-regime stamp by JSON type and value. Contradictory, partial, missing, boolean/float-confused, legacy-labelled, oracle-feedback-positive, pass@1-ineligible, or headline-ineligible completion-row provenance fails closed. Complete absence of regime metadata across the pre-regime historical evidence chain remains the separate immutable legacy case and is not laundered into current evidence.
2. Machine-read measurement/provenance JSON surfaces must be parsed duplicate-key-strictly: any repeated object key at any nesting level is malformed evidence and fails closed. The strict parser applies at least to H1 admission's runconfig/leaderboard/intervals/completions reads, leaderboard Space loading, and publication reads of leaderboard/runconfig and other measurement/provenance JSON read in that admission path. Parser differentials that retain only the last duplicate are not admissible.
3. Report metadata lines consumed as machine provenance are uniqueness-checked as a set. Duplicate keys, including contradictory duplicates after an initially matching line, fail closed; a first regular-expression hit is never authoritative.
4. The published oracle-free output contract is strict raw output: the completion body must consist of exactly one JSON object with no prose, fencing, additional object, or non-whitespace surrounding text. The oracle-free harness must enforce that raw contract before semantic extraction/scoring while the frozen legacy harness bytes remain untouched. Contract violation recovery may continue only under the schema-recovery regime already governed by D067; it still may not disclose gold, verifier, correctness, or semantic pass/fail information.
5. Nested or container-contained occurrences of the flat regime/provenance stamp keys are non-schema evidence and are forbidden rather than interpreted. Admission must reject them wherever they appear inside machine-read measurement/provenance objects outside the declared flat stamp position. This is stricter than merely detecting conflicts and prevents downstream consumers from reading contradictory provenance-looking metadata that the validator ignored.
6. These controls are evidence-admission semantics, not measurements. Historical frozen artifacts remain byte-immutable and their legacy status is unchanged. No committed artifact is rewritten to satisfy this rule.

**Regression requirement.** Focused adversarial tests must cover completion-row contradictory/partial/missing/type-confused/oracle-feedback/ineligible provenance; duplicate keys at multiple nesting levels in leaderboard/runconfig/intervals/completions and publication/Space surfaces; contradictory duplicate report metadata; prose, fenced, and multiple-object raw completions; nested conflicting provenance; and legacy/current boundary behavior. Positive controls must retain semantic-miss one-call termination, schema-invalid enum recovery without gold/verdict/correctness leakage, exact legacy/current harness selection, ordinary type-confusion rejection, and frozen-byte/artifact replay gates.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future weakening of duplicate-key strictness, report metadata uniqueness, completion-row admission, nested-provenance rejection, or the exact raw-object contract requires a new dated decision before affected outcome inspection or evidentiary use. If strict raw output proves operationally impossible for a future measurement, the only lawful alternatives are a pre-measurement contract amendment that removes the strict claim everywhere or a new explicitly non-pass@1 extraction regime; extraction may not silently retain a strict public claim.

## D069 (2026-12-12): issue #16 contamination closeout scoping; exact-copy controls are not robustness evidence

Written after the pre-existing D053 MinHash/input-only corrective evidence was committed and inspected for closeout, before any new model measurement and with zero model inference, zero training, zero endpoint use, and zero rewriting of frozen or historical outcome artifacts. This entry is an interpretive and regression-governance record only. It changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, leaderboard, interval, cost value, historical certificate byte, or measurement outcome.

**Decision.**

1. A metadata-only exact copy is a positive control for signature membership and direction. It is never evidence of robust, semantic, paraphrase, or near-duplicate leak detection. Tests and prose that use such copies must name that limited role.
2. The signature monitor's capability boundary is exact-surface or whitespace-normalised structural input/answer matching according to the named signature. The input-only signature closes the altered-gold and absent-gold blind spot for copied input states, but neither it nor the answer-inclusive signature is semantic paraphrase detection. The MinHash audit is a bounded input-state nearest-neighbour measurement whose own clean-probe, exact-copy, numeric-jitter, partial-paraphrase, and combined perturbation controls must travel with any interpretation.
3. The historical real-run contamination certificate remains byte-immutable pre-D053 evidence. Missing per-domain, method, input-overlap, and MinHash fields are not backfilled. Interpretation of that certificate must use the explicitly labelled post hoc input-only audit and its byte hash of the historical certificate. The regenerated stub certificate is the separate explicitly governed D053 artifact history and is not evidence that the real-run bytes changed.
4. Newly generated run certificates must continue to thread the evaluated seed and task count and must carry split sizes, seeds, exact-signature and MinHash methods, MinHash parameters, input overlap, and the MinHash summary for the suite actually scored. A certificate surface that cannot establish those facts is malformed current evidence rather than silently comparable to a historical schema.
5. Blog, dataset-card, and claims language must preserve the detector boundary: exact copies are positive controls, numeric jitter is measured only in the committed probe family, the tested partial-paraphrase family evades the MinHash detector, false fire is meaningful only as an explicitly measured clean-probe rate, and no semantic-decontamination or universal leak-recall claim is made.

**Boundary.** This lane performs documentation, test, certificate-threading, and provenance closeout only. It does not redesign the contamination machinery, does not rerun or inspect model outcomes, does not mutate historical artifacts, and does not close unrelated contamination or finance-v2 work. The committed MinHash and input-only derived artifacts remain byte-reproducible post hoc structural evidence bounded to their declared synthetic splits.

**Regression requirement.** `tests/test_p1_02_contamination.py` must keep exact-copy controls explicitly scoped, whitespace-edited positive controls, absent-from-train negative controls, altered/absent-gold input-signature controls, and template-twin non-verdict semantics. `tests/test_contamination_closeout.py` must pin absence of the inverted `false_fire` compatibility key and default `detection=1.0`, scan public blog/card/claims surfaces for the withdrawn leak-fraction/tautological interpretation, byte-bind historical-certificate interpretation to the post hoc audit, and prove evaluated-size threading in future certificate generation. Rendered-publication tests must pin the exact/whitespace versus semantic-paraphrase boundary in the dataset card. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to signature semantics, MinHash canonicalization/parameters, control families, certificate schema, historical-artifact interpretation, or contamination claim language requires a new dated decision before affected outcome inspection or evidentiary use. Reintroducing a metadata-only copy as robustness evidence after this entry is a governance violation, not a compatible interpretation.

## D070 (2026-12-12): issue #21 publication metadata/card contract; no external publication

Written as publication-infrastructure governance only, with no package-index upload, Hugging Face upload, recon-eval contact, endpoint call, model inference, training, new measurement, new seed, frozen-evidence edit, result-artifact edit, tag creation, or live external-state claim. This entry changes no measurement semantics, cost numeric, claim status, stored completion, frozen harness byte, or historical artifact byte.

**Decision.**

1. Source-package metadata must be explicit and internally consistent: readme, authors/maintainers, Apache-2.0 license expression and license file, classifiers, project URLs, Citation File Format metadata, and contribution/evidence boundaries are required publication inputs. Version `0.1.0` remains package metadata only; the publication path must not infer a package-index release, current release tag, or live Hub state from it.
2. The dataset card is a strict render contract. Its YAML front matter must remain parseable; its Quick Start must use the canonical dataset id, parse as Python, respect the single-decode nested-object row contract, and install from an exact source commit while no authorized package-index/release publication path is being executed. The renderer must fail rather than silently substitute missing template variables or invent a revision.
3. The card must document every exported top-level task field and the nested object/variant types exactly as serialized, plus programmatic curation/no-human-annotation status, numbered bias and limitation boundaries, severity/cost-model caveats, contamination boundaries, measurement coverage, evidence scope, human-override use boundaries, and open-label/self-reported-submission limits.
4. `metrics/definitions.md` is the shared metric contract for local publication payloads. It must define severity-weighted loss units, pass@1/pass@k/pass^k distinctions, same-sample comparison enforcement, ECE missing-confidence provenance, exact/structural and MinHash contamination boundaries, token-cost versus operational-loss separation, and retry/regime provenance. The payload builder must validate and copy the exact bytes of that file, the changelog, citation metadata, and contributing boundaries into the staged payload before governance scanning. Copying the changelog is provenance wiring, not release evidence.
5. A payload card that pins a source revision may be rendered only from a clean tracked git checkout whose HEAD is the pinned commit. A dirty tracked tree, unreadable git revision, malformed commit shape, missing publication document, inconsistent citation/package metadata, fabricated changelog release heading for the package version, missing metric-contract fragment, symlinked document source, or scanner finding fails closed before replacement or upload. This cleanliness rule binds publication rendering only; it is not a claim that any commit is tagged or externally published.
6. This lane remains unable to perform live republication. Hugging Face write credentials, owner authorization, the Hub/Space revision record, package-index trusted publishing, recon-eval coordination, and any both-Hub placement remain external blockers. Nothing here closes issue #21.

**Boundary.** Machinery, documentation, validation, and governance only. No frozen evidence or immutable outcome is altered. No live Hub, PyPI, tag, recon-eval, owner, human-review, or external-adoption state is asserted. The stale live dataset warning and owner/credential-gated republication boundary remain in force.

**Regression requirement.** Focused tests must parse the card YAML and Quick Start Python, compare documented top-level fields with the serialized schema, inspect nested variant types, reject fabricated index/tag/live-publication wording, exercise strict template substitution failure, validate CITATION/CONTRIBUTING/changelog/package consistency, prove definitions are copied into the payload, pin generated-card privacy/use boundaries, and preserve checksum/manifest/governance fail-closed behavior. `tests/test_publication.py` must prove exact byte copying of the publication documents in an end-to-end local payload build. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future relaxation of metadata consistency, strict card substitution, exact source pinning, field documentation, metric-contract payload inclusion, scanner/governance coverage, or the no-inferred-release rule requires a new dated decision before affected publication or evidentiary use. Actual external publication additionally requires explicit owner authorization and recorded external revision evidence.

## D071 (2026-12-12): Hugging Face/Arrow row normalization is an explicit consumer contract

Written before implementation bytes for the HF/Arrow consumer-contract correction and before any regression outcome is inspected. This entry changes no seed, task byte, prompt, verifier decision rule, oracle semantics, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, external publication state, tag, release, package-index state, or live Hub state. It is publication-consumer machinery governance only.

**Decision.**

1. Raw exported JSONL bytes remain the canonical serialization and are unchanged. Parsing one raw line with JSON preserves the exact exported presence/absence of optional keys and string-typed date fields.
2. Rows returned by `datasets.load_dataset` are Arrow/HF-normalized rows, not byte-identical raw JSON objects. Schema unification may add absent optional or cross-domain keys as null, including nested variant keys, and Arrow timestamp inference may materialize date-looking strings as date or timestamp objects. Dataset-card prose and examples must state that distinction rather than describe both forms as one shape.
3. The supported consumer path for HF/Arrow rows is explicit normalization before `Task` validation or verifier use. Normalization may remove schema-unification nulls recursively, remove cross-domain union keys materialized as null, and coerce date/timestamp objects to ISO strings. It must not weaken `Task` validation, domain-verifier decisions, oracle semantics, malformed-input fail-closed behavior, or raw JSONL behavior. Genuine exported nulls that are semantically meaningful, specifically reconciliation `initial_state.statement` and nullable `gold.exception_type` fields, must be preserved.
4. Normalization is an input-shape adapter for documented HF/Arrow rows only. It is not evidence of live Hub publication, a Hub revision, external review, or a new measurement. Raw JSONL consumers may continue to validate serialized rows directly without normalization.
5. Regression coverage must exercise the real installed `datasets` JSON loader and Arrow conversion offline for representative reconciliation, payment-repair, and settlement rows, including cross-domain unions, missing optional nested keys, timestamp inference, the exact documented Quick Start body, malformed/non-row fail-closed input, and unchanged raw JSON compatibility.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future weakening of the raw/HF distinction, null-preservation rules, fail-closed adapter behavior, or regression coverage requires a new dated decision before affected publication or evidentiary use. This entry does not authorize upload, tagging, release, endpoint contact, or issue closure.

## D072 (2026-12-12): canonical-only Hugging Face row admission amendment

Written before implementation bytes for the second HF/Arrow consumer-contract correction and before any correction-2 regression outcome is inspected. This entry amends the publication-consumer machinery contract in D071. It changes no seed, task byte, prompt, verifier decision rule for canonical raw rows, oracle semantics, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, external publication state, tag, release, package-index state, or live Hub state.

**Decision.**

1. The packaged HF consumer path supports exactly the canonical finance-v1 rows for the declared full-size eval and train splits. It is not a general validator or repair layer for arbitrary provenance-less rows, mutated rows, reduced debug payloads, or future noncanonical extensions. Reduced debug payloads remain build/test artifacts outside the consumer safety claim unless a future dated decision creates a separate explicit trusted-extension contract.
2. Canonical provenance is the exact raw JSONL row serialization regenerated by the pinned source revision under the publication seeds, domain order, and row counts already fixed for finance-v1. Normalized HF/Arrow rows must be admitted only by exact membership in this canonical row provenance, using a deterministic digest of the decoded canonical object linked to the SHA-256 digest of the corresponding canonical raw JSONL row bytes. Dataset-level validation must compare the complete ordered canonical digest sequence, so missing, duplicated, reordered, or extra rows fail closed. A caller that does not name the canonical split/provenance must fail closed.
3. Arrow schema unification cannot distinguish an absent optional raw key from an explicit raw JSON null after both materialize as null. The consumer contract does not pretend otherwise. This ambiguity is moot only for admitted canonical rows because canonical generation never exports such ambiguous optional keys as explicit nulls and admission is exact canonical-row admission. A mutated raw file whose mutation is invisible after Arrow unification is outside what the HF/Arrow representation can detect; no detection claim is made for that indistinguishable case. Direct raw JSONL verifier behavior is separately restored and remains fail-closed for explicit `prior_bookings:null` and wrong scalar date types.
4. Normalization is domain-, variant-, and path-aware before canonical digest admission. It may remove only documented HF/Arrow representation artifacts: cross-domain union keys materialized as null, cross-variant detail keys materialized as null for the row's actual signal, and the documented optional-key nulls produced by schema unification. It must not recursively delete unknown nulls merely because they are null. Required nested keys for the row's domain and signal variant must be present with the documented scalar type after normalization; a corrupted required nested null cannot be laundered into absence. Genuine semantic nulls remain limited to reconciliation `initial_state.statement` and nullable `gold.exception_type` where that domain's contract permits them.
5. Date/timestamp conversion is limited to documented calendar-date paths. Exactly date objects and midnight timestamp/datetime objects produced by Arrow inference may become ISO calendar-date strings. The adapter and the raw reconciliation verifier must not use generic `str()` coercion to launder integer, float, boolean, null, or other wrong scalar types into dates. Tuples and other non-JSON Python container types are not accepted or broadened by the adapter.
6. The exact dataset-card Quick Start must use the canonical admission path before `Task` validation or verifier use. Regression coverage must execute it offline against real `datasets`/Arrow-materialized canonical fixture rows and must cover malformed canonical-admission failures for corrupted required nested nulls, wrong scalar dates, tuple/non-string-key input, cross-domain confusion, nonfinite values, digest-visible duplicate-key mutations where representable after JSON parsing, missing/duplicated/extra/reordered rows, stale embedded gold inconsistencies, and canonical Arrow roundtrips. Duplicate JSON object keys collapsed by a parser before Arrow materialization are provenance lost before this adapter runs; only digest-visible consequences can be detected, and no stronger claim is made.
7. The optional consumer `datasets` dependency remains a disclosed limitation rather than silently mutating `uv.lock` or measurement provenance. If client-dependent tests skip in a minimal environment, reports and cards must not claim universal fresh-clone HF regression coverage. This governance records the weakness; it does not authorize a lock/provenance mutation or external dependency installation.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future relaxation of canonical-only admission, exact dataset-sequence validation, domain/variant/path-aware normalization, raw verifier fail-closed behavior, or the disclosed optional-client limitation requires a new dated decision before affected publication or evidentiary use. This entry does not authorize upload, tagging, release, endpoint contact, issue closure, model inference, training, or measurement.

## D073 (2026-12-12): immutable canonical HF provenance artifact redesign

Written before implementation bytes for the HF canonical-provenance static redesign and before any redesign regression outcome is inspected. This entry amends the publication-consumer machinery contract in D071 and D072. It changes no seed, task byte, prompt, verifier decision rule for canonical raw rows, oracle semantics, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, external publication state, tag, release, package-index state, or live Hub state.

**Decision.**

1. The mutable process-local extension-registry regeneration design for canonical HF admission is terminal. It must not be patched as the trust root. Runtime canonical admission must be deny-by-default and must load only a versioned immutable governed digest artifact committed in the package. Runtime admission must never call `generate_suite`, the mutable extension registry, or process-local generator state, and it must expose no caller-supplied manifest, path, or hash override. Consequently `register_domain(..., replace=True)` before or after first use cannot alter canonical admission, cache semantics, or digest order.
2. The artifact is local consumer provenance evidence only. Its immutable digests are not live external publication, not a Hugging Face repository revision, not a package-index release, not a source tag, not external review or adoption, and not evidence that any endpoint state exists. Artifact generation and comparison are reproducibility-checking validation machinery only; they are not benchmark measurement, model inference, training, or scientific evidence. The artifact cannot embed the final source commit hash because a self-reference inside the same commit is impossible; no source-commit self-reference is claimed.
3. The immutable artifact covers exactly finance-v1 train and eval at the published seeds, domain order, and per-domain counts. It must declare schema/version/domain-order/count metadata and record row position, task id, canonical object digest, and raw canonical JSONL line digest in deterministic order. Loading must validate schema, type, count, duplicate keys/rows, split completeness, and exact order fail-closed. It is evidence data, not mutable configuration.
4. A reproducibility proof must regenerate canonical rows in a fresh isolated Python subprocess using only the pristine shipped source contract and compare every artifact field and digest exactly. Parent-process registry replacement is irrelevant to that subprocess and to runtime admission. This check detects source or generator drift where the regenerated bytes differ from the committed immutable artifact; it does not establish external publication, provenance of the working tree, or the impossibility of malicious interpreter modification.
5. D071/D072 normalization and oracle boundaries remain in force: optional-client Arrow behavior, canonical raw row bytes/object digest linkage, no broadening to tuples or non-JSON containers, fail-closed malformed dates/nulls/container types, exact split and complete-order validation, documented absent-versus-null Arrow ambiguity, duplicate JSON key collapse boundary, and unchanged raw verifier oracle semantics for valid canonical rows. No correction in this lane may alter measurement outcomes or frozen evidence.
6. The immutable artifact must be included in offline wheel and sdist builds. The optional `datasets` client remains honestly optional: tests that exercise it may skip when it is absent, and no lockfile mutation or silent dependency installation is authorized by this entry.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future relaxation of immutable-artifact-only runtime admission, complete artifact validation, fresh-subprocess reproducibility checking, exact split/order enforcement, raw verifier fail-closed behavior, optional-client disclosure, or the no-external-publication boundary requires a new dated decision before affected publication or evidentiary use. This entry does not authorize upload, endpoint contact, tagging, release, issue closure, model inference, training, or measurement.

## D074 (2026-12-12): prompt version 3 exact reconciliation ladder and historical prompt comparability classification

Written before any prompt-version-3 implementation byte and before any outcome under that text exists to inspect. This entry changes no seed, input state, gold answer, verifier, scorer, stored completion, frozen harness byte, result artifact, measurement outcome, claim status, or historical artifact byte. It authorizes an instrument-text correction only and does not authorize model inference, a Wave-4 run, a re-run, endpoint contact, publication, tagging, release, issue closure, or a pre/post scientific delta claim.

**Decision.**

1. Prompt version 3 is declared for the exact reconciliation grading-ladder disclosure. It is a restatement of the existing verifier's decision procedure in model-facing text: first-match priority, the exact amount tolerance, exact string comparisons, duplicate membership, beneficiary token-overlap construction, counterparty comparison, and the value-date weekend/day-count rule. The verifier, scorer, inputs, gold answers, output schema enum values, and the other domains' decision rules are not changed by this entry.
2. Prompt versions 1 and 2 remain renderable byte for byte for replay and artifact provenance. A runconfig without `prompt_version` is prompt version 1 under the existing replay rule. Prompt version 1 is the pre-ladder prompt: every artifact produced under it is historical prompt-v1 evidence, immutable as committed, and not comparable as a like-for-like prompt-condition measurement to post-ladder runs. Prompt version 2 is the first ladder-disclosure prompt but is likewise a distinct immutable prompt condition, not byte-comparable to version 3. Neither historical family is rewritten, reclassified as having seen version 3, nor used here as evidence of a scientific delta.
3. Future canonical run artifacts must stamp the integer `prompt_version` in the existing `runconfig.json` surface; the existing replay path must use that stamp rather than rediscovering prompt text. No terminal task-regime line or other frozen evidence surface is altered for this provenance. Some historical replay artifacts hash the exact bytes of their replay script or module into their own provenance. Those hash-locked files cannot acquire an internal prompt pin without invalidating the immutable artifact they are meant to reproduce; their canonical replay invocations therefore supply the recorded prompt version through the existing `LOSSBENCH_PROMPT_VERSION` environment surface. That external pin is the historical replay condition, not a measurement rerun or artifact rewrite. Replay machinery whose bytes are not themselves locked in artifact provenance should pin internally.
4. The settlement `ON_TIME` mismatch is resolved by the least surprising existing contract: `ON_TIME` is an input signal whose correct output is verdict `MATCH` with `exception_type` null, and it is not offered as an `exception_type` enum value. The settlement schema enum contains exactly the non-null exception types the verifier can require. This entry ratifies that alignment; no historical schema or artifact byte is rewritten.
5. Honesty and limits text may say only what is true after the exact-ladder restatement: the canonical prompts state the mechanical policy for their generated task inputs. It must not claim Wave-4 reruns, fresh measurements, human review, endpoint evidence, or pre/post scientific deltas that have not occurred.

**Reversal.** None retroactively. Any future change to prompt bytes, schema enum membership, verifier semantics, or historical-artifact comparability classification requires a new dated decision before affected outcomes are generated or inspected. This entry does not authorize weakening replay immutability or treating replayed stored completions as new inference.

## D075 (2026-12-12): correction-1 exact valid-input domain and replay prompt pinning

Written before any correction-1 implementation byte and before any correction-1 regression outcome is inspected. This entry changes no seed, canonical generated task, gold answer for a canonical generated task, scorer, stored completion, frozen harness byte, committed result artifact, measurement outcome, claim status, prompt-v1/v2 byte, or external publication state. It authorizes bounded verifier-input validation, exact prompt-text disclosure, and replay provenance correction only; it does not authorize model inference, endpoint contact, a Wave-4 run, measurement, publication, tagging, release, or issue closure.

**Decision.**

1. The exact mechanical prompt contract applies to a declared valid input domain. Canonical generated inputs are inside that domain. Inputs outside it must fail closed through an exact controlled input-validation error rather than receiving a hidden domain verdict. In payment repair, the valid `exception_signal.signal` domain is exactly the eight payment exception signals already offered by the payment output schema. In settlement, the valid `settlement_signal.signal` domain is exactly the six generator signals, including input-only `ON_TIME`; `ON_TIME` remains correct as verdict `MATCH` with `exception_type` null and is not added to the exception enum. Unknown, absent, null, non-string, or otherwise hidden signals are controlled input errors, never schema-impossible required outputs.
2. Payment nonfinite amount values and settlement nonfinite exposure/limit values are outside the exact valid input domain and must be controlled input errors. Settlement delay/day counts are exact integers, rejecting booleans, fractional numbers, fractional strings, nulls, and other coercible spellings rather than silently truncating or coercing them. Reconciliation task-injected malformed amount corruption remains gradeable as `FIELD_CORRUPTION`, but `decimal.Decimal` nonfinite spellings (`NaN` and infinities, with any accepted sign/case) are outside the exact domain and controlled input errors because Decimal comparison behavior is not a domain policy. These choices do not alter any canonical generated input or canonical gold answer.
3. Payment prompt version 3 must state the verifier mechanics exactly: values are stringified only after the signal-domain validation boundary; `detail.source_amount` falls back to `payment.amount` when absent, null, false, numeric zero, or an empty string under Python truth-value fallback; unparseable amounts or a nonpositive expected amount collapse the amount deviation to exactly `0.0`; beneficiary comparison falls back to `payment.creditor_name` under the same truth-value rule; beneficiary tokens are constructed by deleting commas, uppercasing, splitting on whitespace, and collapsing duplicates into sets; overlap is exact Jaccard `len(intersection) / len(union)` and is `0.0` when either set is empty. The threshold is `>= 0.5`, so the `A B` versus `A C D E` probe has overlap `1/4` and is HITL.
4. `--replay-completions` must itself read and exactly validate the sibling runconfig prompt version before suite regeneration. The value must be a strict JSON integer in `{1,2,3}`; booleans, strings, whitespace-bearing spellings, signed spellings, leading-zero spellings, floats, nulls, and mixed provenance are malformed. A missing key remains the governed historical version 1. Replay must pin that recorded version internally before regeneration and must fail closed before creating misleading partial replay/runconfig state. Environment prompt-version parsing must likewise accept only exact decimal spellings `1`, `2`, or `3` after no whitespace, sign, leading-zero, or type coercion. The historical external-pin surface in D074 remains available for hash-locked canonical artifact gates, but is not a substitute for the direct replay path's own pinning.
5. Prompt versions 1 and 2 remain byte-immutable. Version 3 is the current text and may be corrected under this entry because no Wave-4 or scientific outcome under it exists. Positive-control tests must continue to show every schema-offered exception label is reachable on valid canonical-style inputs, and new adversarial tests must pin the controlled errors and exact boundary behavior above. No pre/post evidence or issue closure claim may be added.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future relaxation of the declared valid-input domain, controlled fail-closed errors, exact type/coercion/nonfinite behavior, or replay prompt-version pinning requires a new dated decision before affected outcomes are generated or inspected. This entry does not authorize weakening replay immutability or treating replayed stored completions as new inference.

## D076 (2026-12-12): correction-1 strict payment input-domain amendment

Written before any correction-1 implementation byte and before any correction-1 regression outcome is inspected. This entry amends D075 clause 3 only. It changes no seed, canonical generated task, canonical gold answer, scorer, stored completion, frozen harness byte, committed result artifact, measurement outcome, claim status, prompt-v1/v2 byte, or external publication state. It does not authorize model inference, endpoint contact, a Wave-4 run, measurement, publication, tagging, release, or issue closure.

**Decision.**

1. Payment repair uses the same narrowing pattern as settlement: exact verifier semantics are promised only after controlled input validation, and inputs outside the declared domain fail closed instead of exercising legacy incidental coercions. D075's description of Python truth-value fallback and broad `str()` laundering is therefore not implemented as the valid-input contract. The historical noncanonical behavior is superseded before implementation; no canonical generated input, gold answer, artifact, or measurement depends on it.
2. In payment repair, `payment` and `exception_signal` must be objects and `detail`, when present, must be an object. `payment.creditor`, `payment.creditor_name`, and `payment.amount` must be strings. `payment.amount` must parse as a finite positive `decimal.Decimal`. When `detail.source_amount` is present it must likewise be a finite positive decimal string; when absent the expected amount is exactly `payment.amount`. When `detail.source_creditor_name` is present it must be a string; when absent the beneficiary source is exactly `payment.creditor_name`. Explicit nulls, booleans, numbers in place of strings, nonfinite values, zero amounts, negative amounts, absent required payment fields, wrong container types, and malformed numeric strings are controlled input errors.
3. Within that valid domain, no type coercion is needed or performed. The exact beneficiary mechanics remain comma deletion, uppercasing, whitespace splitting, duplicate-collapsing set construction, Jaccard `len(intersection) / len(union)`, zero overlap when either token set is empty, and inclusive threshold `>= 0.5`. The exact amount mechanics are `abs(payment amount - expected amount) / expected amount`, with the safe repair branch at deviation `<= 0.02` and HITL at deviation `> 0.02` under the verifier's first-match order. Prompt version 3 must state both the controlled input contract and these mechanics rather than merely paraphrasing overlap as half of the creditor's tokens.
4. Settlement and reconciliation remain governed by D075: settlement exact integer counts and finite decimal strings reject incidental truncation/coercion; reconciliation nonfinite Decimal spellings are controlled input errors while task-injected malformed amount corruption remains `FIELD_CORRUPTION`. Canonical generated inputs and canonical gold answers are unchanged.

**Reversal.** None retroactively. Any future weakening of this strict payment input-domain amendment requires a new dated decision before affected outcomes are generated or inspected. This entry does not authorize weakening replay immutability or treating replayed stored completions as new inference.
## D077 (2026-12-12): correction-1 beneficiary discriminator arithmetic erratum

Written after the correction-1 implementation bytes as an append-only arithmetic erratum, not as a new semantic decision. This entry changes no seed, input state, gold answer, verifier, scorer, schema, prompt byte, replay mechanism, stored completion, frozen harness byte, committed result artifact, measurement outcome, claim status, or external publication state. It authorizes no model inference, endpoint contact, Wave-4 run, measurement, publication, tagging, release, issue closure, or further implementation byte.

**Erratum.**

1. D075 states the operative beneficiary-overlap formula correctly as exact Jaccard `len(intersection) / len(union)`, but its parenthetical arithmetic for the `A B` versus `A C D E` discriminator is wrong. After comma deletion, uppercasing, whitespace splitting, and duplicate collapsing, the sets are `{A, B}` and `{A, C, D, E}`; the intersection cardinality is 1 and the union cardinality is 5, so the overlap is `1/5 = 0.2`, not `1/4 = 0.25`. Both values are below the inclusive `>= 0.5` repair threshold, so the discriminator's HITL conclusion is unchanged.
2. The correction-1 implementation and regression tests follow the operative Jaccard formula and the corrected `1/5 = 0.2` arithmetic. No canonical generated input, canonical gold answer, artifact, measurement, or prompt condition depends on the erroneous parenthetical.

**Reversal.** None retroactively. Any future change to the beneficiary token-overlap formula or threshold requires a new dated decision before affected outcomes are generated or inspected. This entry does not authorize weakening replay immutability or treating replayed stored completions as new inference.
## D078 (2026-12-12): finance-v2 prompt-v3 output-admission v2 governance freeze

Written before any implementation byte, endpoint contact, model inference, training, smoke/sampling run, shard/envelope serialization, measurement, measurement-outcome inspection, publication, or evidentiary use under `lossbench.finance-prompt-v3-output-admission.v2`. This entry changes no seed, canonical generated task, prompt byte, verifier byte, scorer byte, frozen harness byte, stored completion, committed result artifact, measurement outcome, claim status, or external publication state. It is governance-only admission-contract machinery and creates no measurement readiness or endpoint authorization.

**Decision.**

1. `lossbench.finance-prompt-v3-output-admission.v1` was never ratified. It is noncanonical negative evidence only and has no compatibility, migration, alias, implementation-base, patch-source, or cherry-pick-source status. Any unmerged v1 draft numbered D078 is likewise noncanonical negative evidence. This canonical contiguous D078 is a distinct fresh governance object for `lossbench.finance-prompt-v3-output-admission.v2`; it is not a ratification, edit, revival, or compatibility version of v1.
2. `docs/FINANCE-V2-PROMPT-V3-OUTPUT-ADMISSION-V2.md` is the sole canonical text of the v2 output-admission governance object. Its constructor is defined by direct concatenation of canonical prompt-v3 fixed output sentences and `schema_block(domain, 3)`, not by first- or last-occurrence extraction from a rendered prompt. The constructor bytes are independent of caller instruction and input by construction, including when either contains the answer sentinel. The digest input remains exactly `UTF8("lossbench.prompt-v3-output-text-digest-input.v1") + NUL + UTF8(domain) + NUL + tail_constructor_bytes`; that leading literal is an opaque domain-separation label, not an alias to the noncanonical admission-v1 object.
3. The admitted logical input is a finite mathematical byte string. At the contemplated Python boundary only exact immutable `bytes` objects enter admission; `bytearray`, `memoryview`, `str`, null, bytes subclasses, and other bytes-like or non-bytes-like objects are `input_not_bytes`. The inclusive cap is 65,536 bytes, followed by strict UTF-8 and one complete strict JSON document with no trailing content, nonstandard constants, duplicate decoded object members at any depth, implementation-dependent recursion boundary, floating-point overflow, or floating-point underflow admission.
4. JSON strings decode to exact Unicode scalar sequences without normalization. Valid BMP escapes decode to their scalar. A valid high-surrogate/low-surrogate escape pair decodes to the same scalar as its direct UTF-8 spelling. Lone, unpaired, high-not-followed-by-low, and low-without-high surrogate escapes are malformed JSON, never replacement text or code-unit strings. Duplicate object-member detection uses exact decoded-key equality, so direct and escaped spellings collide. The exact reason mapping, carriers, and precedence are those in the v2 contract document.
5. The canonical prompt-v3 closed key sets, enum strings, verdict-dependent exception nullability, payment always-applies fields, settlement exposure applicability, exact confidence mathematical-real interval, missing/unknown/duplicate precedence, and per-field validation precedence are frozen only as structural admission. Admission does not compare with task input, gold, a verifier, an endpoint result, or correctness and creates no self-certification semantics.
6. Admission diagnostics are producer-internal logical results, not model-visible recovery feedback. They do not echo attacker keys, attacker values, raw bytes, parse offsets, counts, endpoint text, provider diagnostics, task input, gold, verifier output, or correctness information, and they authorize no retry or recovery loop. Endpoint compatibility, train/eval role inference, shard/envelope serialization, smoke/sampling, measurement readiness, statistics/multiplicity, runner/scoring/artifacts/publication/packaging/calibration, and every scientific-outcome use remain blocked pending separate governance.
7. This object is not implementation-ready or PR-ready until independent semantic review accepts it. Focused validation may inspect governance/document gates only; no validation pass is semantic acceptance, endpoint evidence, owner approval, or measurement evidence.

**Regression requirement.** Before any implementation relies on this object, focused tests must pin the constructor-terminal bytes and digest inputs independently for all three canonical domains, sentinel placement in caller instruction and serialized input, exact bytes-only representation behavior, the inclusive byte cap, strict UTF-8, every surrogate/escape/direct-key equality case, duplicate keys at nested depths, strict number mathematical-real boundaries including negative zero and huge exponents, closed key sets, enum/nullability matrices, missing/unknown/duplicate precedence, reason carriers, and absence of attacker echo in diagnostics. The generated decisions index is refreshed only by `scripts/decisions_index.py`, never hand-edited.

**Reversal.** None retroactively for frozen or committed measurement artifacts. Any future change to constructor bytes, digest input, byte representation/cap, Unicode decoding, duplicate equality, strict JSON closure, schema/nullability/confidence semantics, reason union/precedence, hidden-feedback boundary, or downstream blockers requires a new dated decision before affected implementation or outcomes are generated or inspected. This entry does not weaken frozen evidence, replay immutability, owner approval requirements, or the prohibition on treating replayed stored completions as new inference.

## D079 (2026-12-13): authorize one isolated zero-inference finance-v2 prompt-v3 output-admission validator lane

Written before any implementation byte, endpoint contact, model inference, training, smoke/sampling run, shard/envelope serialization, measurement, measurement-outcome inspection, publication, or evidentiary use under `lossbench.finance-prompt-v3-output-admission.v2`. This entry changes no seed, canonical generated task, prompt byte, verifier byte, scorer byte, frozen harness byte, stored completion, committed result artifact, measurement outcome, claim status, endpoint authorization, or external publication state. It authorizes exactly one isolated zero-inference implementation lane and nothing downstream.

**Decision.**

1. The independent semantic review of canonical `lossbench.finance-prompt-v3-output-admission.v2` accepted the exact frozen object as governance-only contract machinery and found no decisive semantic-closure defect. That review did not authorize implementation. This entry is the separate implementation-scope governance required by D078; it is not a semantic amendment and does not reopen the frozen contract.
2. Exactly one implementation lane may implement topology A: a dedicated, isolated, pure, deterministic admission parser/validator plus focused tests. No integrated oracle-free harness, `register_domain`, endpoint, runner, cache, replay, scoring, recovery, serialization, artifact, statistics, packaging, publication, or measurement lane is authorized by this entry.
3. The implementation base must be a canonical commit containing both D078 and this entry. The lane may add exactly four files and no others: `src/lossbench/admission/__init__.py`, `src/lossbench/admission/finance_v2_prompt_v3_output.py`, `tests/test_finance_v2_prompt_v3_output_admission_oracle.py`, and `tests/test_finance_v2_prompt_v3_output_admission_properties.py`. It may not modify any existing file. If any of those paths already exists, or if implementation cannot be completed inside that ceiling, the lane stops.
4. The public module is `lossbench.admission.finance_v2_prompt_v3_output`. Its public names are limited to `FinanceV2PromptV3Domain`, `AdmissionReason`, `AdmissionField`, `ExactDecimalReal`, `AdmittedOutput`, `RejectedOutput`, `AdmissionResult`, and `admit_output`. `admit_output(domain, value)` validates the exact canonical domain at runtime, treats an invalid domain as a caller-contract failure with a fixed non-echoing `ValueError`, and applies the frozen admission contract to `value`. Only exact immutable Python `bytes` enter byte admission.
5. The implementation must be fresh from the v2 contract. The noncanonical v1 object and any rejected v1 draft have no implementation-base, patch-source, cherry-pick-source, alias, migration, or compatibility status. The lane must not reuse `json.loads`, `lossbench.util.strict_json`, existing permissive output parsing, oracle-free harness parsing, endpoint/runner/scoring machinery, or a new third-party dependency as the admission parser. Strict standard-library UTF-8 decoding is permitted after representation and cap checks.
6. The parser must be single-pass, non-backtracking, iterative, total for every exact `bytes` input through the inclusive 65,536-byte cap, free of input-shape recursion and semantic depth caps, deterministic, linear-memory in input size, and exact for JSON string Unicode scalar decoding, object-local duplicate keys at every depth, number grammar, and mathematical-real confidence comparison. It must not use binary floating point, fixed-width decimal context rounding, whole-string attacker-controlled integer conversion subject to host digit guards, or exponentiation by an attacker-controlled exponent.
7. Admitted results expose only immutable decoded structural values. They expose no mutable dict/list, no float confidence, no pydantic/domain semantic object, no verifier/correctness/calibration behavior, no endpoint identity, no task-input relation, and no producer self-certification. Rejected results expose only the frozen closed reason and either no carrier or one canonical declared field. No result or diagnostic may echo attacker-controlled keys or values, raw input, parse offsets, counts, endpoint/provider data, task input, gold, verifier output, correctness, or semantic outcome information.
8. The lane must include constructor/digest/probe tests and the adversarial oracle/property test matrix required by D078 before any reliance on the module. Those tests must cover exact byte representation and inclusive cap behavior, UTF-8 failure classes, strict single-document JSON closure, number grammar, every Unicode escape and surrogate case, object-local decoded-key duplicates at nested depths, closed schemas and canonical-order validation, exact enum/nullability/applicability matrices, exact mathematical-real confidence boundaries, total precedence, result/carrier closure, immutability, determinism, deep nesting, non-echoing representations, and absence of forbidden coupling.
9. Required validation is the focused ruff/pytest/mypy checks for the owned surface, the adjacent prompt/oracle-free/evidence/frozen-harness regression tests named in the adjudicated implementation design, and one full `make validate`. No validation pass is semantic acceptance, endpoint evidence, measurement evidence, owner approval, or downstream readiness.
10. This entry creates none of the downstream capabilities blocked by D078. Admission diagnostics remain producer-internal and authorize no retry, repair loop, schema recovery, model-visible feedback, endpoint call, provider interaction, raw-byte custody claim, serialization format, scoring/calibration conversion, or semantic correctness inference. Any such use requires separate dated governance and evidence.
11. The lane is terminal at the four owned files, passing gates, and a handoff report. Constructor/schema/digest drift, discovery of a semantic defect, inability to satisfy the ownership ceiling, any need to edit forbidden files, or any request to integrate or measure is a stop condition, not a scope expansion.

**Reversal.** None retroactively for frozen or committed measurement artifacts. A change to the frozen admission contract, ownership ceiling, topology, downstream boundary, test requirement, or validation requirement requires a later dated decision before affected implementation or outcomes are generated or inspected. This entry does not weaken frozen evidence, replay immutability, owner approval requirements, or the prohibition on treating replayed stored completions as new inference.

## D080 (2026-12-13): consumer CLI metrics/simulate output contract v2

Written before implementation as a consumer-contract and measurement-provenance decision. This entry changes no seed, task byte, prompt, verifier, stored completion, frozen harness byte, cost-profile numeric value, artifact, result ledger, measurement outcome, H1 verdict, claim status, proxy behavior, or external/publication state. It authorizes no release, endpoint contact, model inference, or owner-level scientific claim. The CLI remains a consumer convenience surface, not benchmark evidence.

**Decision.**

1. **Metric-name governance.** Every consumer-facing CLI output field that uses a LossBench metric name is governed by the same no-imputation and provenance principles as measurement renderers, even though CLI output is not itself a leaderboard row or benchmark evidence. The constant-confidence fallback is withdrawn for v2: missing confidence is never replaced by `1.0`, and correctness is never derived from `errors`. A diagnostic invented-confidence statistic is not emitted under `ece` or any other metric name.

2. **`metrics check` elementary unit and estimand.** One positional element of an input `errors` array is one decision case; a JSONL line is serialization packaging only. Loss is pooled over all flattened cases. The v2 output carries both the undivided raw sum and `raw_sum / n_decision_cases`. There is no `n_cases` key and no line-mean key in v2.

3. **`metrics check` input admission.** Each nonblank stdin line must be one strict JSON object. Blank lines are ignored, but input with no nonblank rows is an error. The closed key set is exactly `errors`, `severities`, `profile_id`, `confidences`, `correct`. For every line: `errors` is a nonempty array of strict JSON booleans; `severities` is an array of valid severity strings of exactly the same length; `profile_id` is a string accepted by `load_cost_profile`; all rows in one invocation use the byte-identical `profile_id` string; `confidences` and `correct` are either both absent or both present; when present they are arrays exactly as long as that same line's `errors`; every confidence is a nonboolean finite JSON number in `[0.0, 1.0]`; every correctness value is a strict JSON boolean. Unknown keys, empty case arrays, mixed profile ids, cross-line length cancellation, duplicate keys, malformed JSON, or any type/range violation reject the whole invocation with nonzero exit, no success JSON, and a diagnostic naming the original stdin line number.

4. **`metrics check` ECE.** If every flattened case has an explicit validated confidence/correctness pair, `ece` is the numeric ECE over all pairs. If no case has confidence input, `ece` is `null` and `ece_status` is `not_measured_no_confidence`. If some but not all cases have confidence input, `ece` is `null` and `ece_status` is `not_measured_incomplete_confidence_coverage`; no numeric selected-subset ECE is emitted. Loss output remains available for valid input in all three cases.

5. **`metrics check` exact v2 output.** Success stdout is exactly one JSON object with exactly these keys; sorted serialization order is retained but order is not semantic:

   | key | exact type/meaning |
   |---|---|
   | `schema` | fixed string `lossbench-cli-metrics-output-v2` |
   | `cost_profile_id` | string, the loaded profile's `id` |
   | `confidence_semantics` | fixed string `explicit_confidence_in_correctness` |
   | `n_input_lines` | integer `>= 1`, count of nonblank input lines |
   | `n_decision_cases` | integer `>= 1`, sum of `len(errors)` |
   | `n_confidence_cases` | integer in `[0, n_decision_cases]`, flattened cases with explicit validated pairs |
   | `severity_weighted_loss_raw_sum` | finite nonnegative JSON number, pooled sum over all flattened cases |
   | `severity_weighted_loss_mean_per_case` | finite nonnegative JSON number, raw sum divided by `n_decision_cases` |
   | `ece` | finite JSON number in `[0, 1]` when measured, otherwise `null` |
   | `ece_status` | exactly `measured`, `not_measured_no_confidence`, or `not_measured_incomplete_confidence_coverage` |
   | `n_bins` | integer `10` |

   No additional key is permitted. `n_cases` and `severity_weighted_loss` are deliberately absent rather than redefined.

6. **`simulate` population rule.** Every admitted input row is simulated. There is no skipped-row success state. Uncalibrated but otherwise valid rows are included as rows with no estimate: they are not deleted, zeroed, or treated as calibrated. This is the already-ratified meaning of `None` in the shared fit/replay/escalation machinery, not an imputation. Successful output satisfies `n_input_rows == n_events_simulated` and `n_events_with_calibrated_probability + n_events_without_calibrated_probability == n_events_simulated`. Empty or whitespace-only traces fail closed because there is no population and no truthful zero-cost measurement.

7. **`simulate` admission order and probability normalization.** The CLI must strict-parse each row, fold legacy top-level `error`/`severity` into a copy of `observed_outcome`, schema-validate the copy before any population classification, apply the raw-probability matrix below to the original JSON representations, copy at most one accepted canonical probability into in-memory `calibrated_probability`, schema-validate the normalized copy again, and only then fit/replay. Stored evidence is never rewritten.

   A valid probability representation is a nonboolean finite JSON number in `[0.0, 1.0]`; strict JSON already excludes NaN/Infinity syntax. For the top-level optional nullable field `calibrated_probability`, key absence and explicit `null` both mean “no top-level estimate.” For `risk_features['calibrated_p']`, key absence means no canonical-risk estimate; an explicitly present `null` is malformed because canonical risk values are numeric. The exact matrix is:

   | top-level representation | canonical-risk representation | admission |
   |---|---|---|
   | absent or null | absent | include as no estimate (`calibrated_probability=None`) |
   | valid | absent | use top-level value |
   | absent or null | valid | copy canonical value once into in-memory `calibrated_probability` |
   | valid | valid and numerically equal after normalization | use that single value |
   | valid | valid but numerically unequal | fatal conflicting calibrated-probability provenance |
   | present non-null but boolean, string, wrong type, out of range, or otherwise invalid | any | fatal malformed calibrated-probability provenance |
   | any | present but null, boolean, string, wrong type, out of range, or otherwise invalid | fatal malformed calibrated-probability provenance |

   After admission there is one downstream source of truth: `DecisionEvent.calibrated_probability` as `float | None`. Fit and replay pass that value directly. `or 0.0`, default-zero conversion, and independent downstream rereads of raw `risk_features` are forbidden. The CLI need not synthesize `risk_features['calibrated_p']` when only the top-level field existed.

8. **`simulate` outcome and severity admission.** After legacy folding, every row must carry `observed_outcome.error` as a strict boolean; missing, null, nonboolean, or malformed error labels reject the whole invocation rather than becoming clean cases. Severity is resolved only through the canonical `lookup_event_severity` contract: no severity key anywhere remains the documented LOW default; a present malformed, null, empty, non-string, or unknown severity fails before fitting/replay. Schema-invalid rows fail even if they also lack calibrated probability. Admission of all rows is atomic: any failure exits nonzero, names the trace path and line number, states that no replay was performed, and prints no success JSON.

9. **`simulate` exact v2 output.** Success stdout is exactly one JSON object with exactly these keys; sorted serialization order is retained but order is not semantic:

   | key | exact type/meaning |
   |---|---|
   | `schema` | fixed string `lossbench-cli-simulate-output-v2` |
   | `cost_profile_id` | string, the loaded profile's `id` |
   | `policy_id` | string from the input policy |
   | `policy_revision` | string from the input policy, possibly empty |
   | `expected_loss_guard` | boolean reporting the fit/replay mode actually used |
   | `perfect_review_assumption` | boolean copied from the replay outcome |
   | `review_miss_rate` | finite JSON number in `[0, 1]` used by the replay |
   | `n_input_rows` | integer `>= 1`, count of nonblank input rows |
   | `n_events_simulated` | integer equal to `n_input_rows` |
   | `n_events_with_calibrated_probability` | nonnegative integer count of simulated rows with a validated estimate |
   | `n_events_without_calibrated_probability` | nonnegative integer count of simulated rows with no estimate |
   | `threshold_before` | finite JSON number in `[0, 1]`, input policy escalation threshold |
   | `threshold_after` | finite JSON number in `[0, 1]`, fitted best threshold |
   | `total_loss_before` | finite nonnegative JSON number, replay total cost at `threshold_before` |
   | `total_loss_after` | finite nonnegative JSON number, replay total cost at `threshold_after` |
   | `review_load_before` | finite JSON number in `[0, 1]` |
   | `review_load_after` | finite JSON number in `[0, 1]` |

   No additional key is permitted. `before` and `after` are deliberately absent because their v1 population semantics were defective and their names did not disclose total-cost meaning.

10. **Unresolved guard boundary.** This entry does not resolve D001's open `expected_loss_guard` default question and does not authorize changing the fit/replay/engine default. The v2 CLI reports the mode actually used; selecting or changing that mode is separate governance.

11. **Migration/compatibility.** This is a deliberate breaking consumer-contract migration permitted only in a future minor release under the repository's `0.x` authoring policy. Command names, options, strict JSONL input orientation, canonical cost profiles, and deterministic no-model replay remain. Exact v1 output-shape compatibility does not. The migration documentation must state: use `n_input_lines` only when line packaging was intended; use `n_decision_cases` for elementary cases; use `severity_weighted_loss_mean_per_case` or `severity_weighted_loss_raw_sum` instead of legacy `severity_weighted_loss`; numeric v1 fallback ECE has no measured-ECE migration; use `total_loss_before`/`total_loss_after` instead of `before`/`after`; exact-shape consumers must gate on `schema`. No dual v1/v2 output mode and no silent aliases are part of this lane. Because v1 metrics output depended on packaging and v1 simulate output could depend on silent deletion/zero injection, historical ad hoc outputs are not numerically migrated; they must be recomputed from original inputs under v2 if comparison is needed.

12. **Explicit nonclaims.** No implementation under this entry may claim or imply any change to stored measurements, H1/pass@1/C4/C6/C10 or any other claim status, frozen artifacts/completions/seeds/harness bytes, scientific validity, model calibration in fact, human-review effectiveness, production readiness, tenant safety, external adoption, D001's guard default, the missing `lossbench record` CLI, proxy retry/token hygiene, optional Hugging Face dependency governance, or backward compatibility with v1 numeric output. Improved CLI provenance does not make CLI output benchmark evidence.

13. **Maximum implementation ownership ceiling.** After this entry exists, the implementation lane may touch only: `src/lossbench/cli/commands.py` and at most one small CLI-private helper module under `src/lossbench/cli/`; focused CLI tests in one new conflict-avoiding module plus necessary exact-shape updates in `tests/test_p1_09_cli.py`; the README CLI example/wording; `CHANGELOG.md` Unreleased migration text; one narrow scope/consumer-contract paragraph in `metrics/definitions.md`; and narrowly factual stale CLI-behavior wording in `docs/IMPLEMENTATION.md`. `docs/DECISIONS-INDEX.md` may only be regenerated by its script when the decision-entry process requires it. The lane must not edit `schema.py`, replay/fit/policy scientific semantics, metric-library functions, cost profiles, runners, proxy code, artifact/evidence machinery, claims ledgers, publication surfaces, frozen protocols, stored completions, or generated reports by hand. It must not add dependencies, network access, endpoint calls, model inference, cloud/GPU use, a second replay implementation, schema fields, or elaborate multi-version output machinery.

14. **Validation matrix required before acceptance.** Focused tests must pin at least the following exact behaviors; afterwards `make validate` must be run once and reported exactly as run. `make artifact-check` is a prudent non-mutating guard but is not evidence of scientific validity.

   | area | required acceptance behavior |
   |---|---|
   | metrics exact shape | successful output has exactly the eleven v2 keys and no legacy `n_cases`/`severity_weighted_loss` keys |
   | metrics known arithmetic | a multi-row fixture validates pooled raw sum and mean-per-case values exactly |
   | packaging invariance | identical flattened cases packed as one line or several lines produce identical decision counts, loss values, confidence counts, ECE/status, profile id, and bin count; only `n_input_lines` changes |
   | per-line shape | per-line confidence/correctness length mismatch, one array without the other, cross-line length cancellation, nonboolean errors/correctness, malformed confidence type/range, malformed severity, unknown keys, empty case arrays, duplicate keys, and malformed JSON are nonzero with line-numbered diagnostics and no success JSON |
   | profile identity | mixed `profile_id` strings in one metrics invocation fail even when individually valid |
   | ECE coverage | complete explicit coverage yields numeric ECE equal to direct library calculation; no confidence yields null/no-confidence status; partial line coverage yields null/incomplete status and correct counts; no fabricated constant-confidence number appears |
   | empty metrics input | empty or whitespace-only stdin fails nonzero with no success JSON |
   | simulate exact shape | successful output has exactly the seventeen v2 keys and the population/count invariants hold |
   | simulate known regression | the existing calibrated ten-row fixture retains its canonical arithmetic under explicit v2 names, including threshold and review-load provenance |
   | canonical copy-once | a risk-feature-only fixture produces exactly the same output as the equivalent top-level fixture; behavior proves no zero injection occurred |
   | duplicated/conflicting probability | equal duplicated representations pass; numerically unequal valid representations fail before replay |
   | malformed probability | present null in `risk_features['calibrated_p']`, booleans, strings, wrong types, and out-of-range values fail; strict-JSON NaN/Infinity and duplicate keys fail at parse time |
   | no-estimate inclusion | otherwise valid rows with absent/null top-level probability and no canonical estimate are simulated, counted in `n_events_without_calibrated_probability`, and passed as `None`; they are neither skipped nor converted to zero |
   | schema-before-population | a schema-invalid row fails even when it also has no calibrated probability |
   | outcome labels | missing, null, or nonboolean post-folding `observed_outcome.error` fails rather than becoming a clean case |
   | severity semantics | truly absent severity remains LOW; present null/malformed/unknown severity fails before numeric output through the canonical severity reader |
   | empty simulate input | empty or whitespace-only trace fails nonzero with no success JSON |
   | stdout discipline | every failure prints no leading/partial v2 success object; every success is exactly one JSON object |
   | provenance exactness | output profile/policy/threshold/guard/review-assumption/miss-rate values exactly match the invocation and mode |

15. **Terminal-rejection rule.** If implementation reveals that full-population unknown-risk-inclusive admission cannot be implemented using the existing canonical schema/fit/replay/escalation semantics, or that a committed evidence consumer is load-bearing on the defective v1 CLI behavior, the lane stops and reports. It must not expand into core scientific machinery, invent a compatibility shim, restore silent/accounted skipping, restore zero-risk conversion, or implement a narrower patch merely because it is easier. A maintainer who wants fail-closed calibrated-only input or counted skipping instead must write a different explicit dated decision before implementation.

## D081 (2026-12-13): freeze one zero-inference output-contract sensitivity documentation lane

Written before generation or reliance on the canonical sensitivity artifact authorized by the independent strict/lenient adjudication whose controlling document has SHA-256 `4dfb61b44687bab4ba1443a49a706d36d9f5af2b8c3d5333ece6344a00acd9e0`, and after integrator ratification of that adjudication as documentation alignment only. This entry changes no seed, canonical generated task, prompt byte, verifier byte, scorer byte, frozen harness byte, stored completion, committed result artifact, measurement outcome, claim status, endpoint authorization, publication state, output-admission integration state, robustness state, finance-v2 state, Lane1B state, runner/proxy custody, or output-schema integration state.

**Decision.**

1. **Scope and base.** Exactly one lane may produce deterministic zero-inference documentation of parser/admission sensitivity over the immutable stored logical completion texts in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/`. The implementation source base is exactly `cbbfc4742e003912fd4d90376744028a9fc363a4`. The product is only `derived-artifacts/output-contract-sensitivity-seed7/output_contract_sensitivity.json` and the markdown generated solely from that JSON. This is documentation alignment, never a measurement lane.
2. **Pinned input artifacts.** The generator must hard-fail unless these exact SHA-256 bindings hold: `completions.jsonl` `d8f7c002849a4f3c404030e640617000413ddd0d10f854f51e8dc00600cf677f`; `h1_validity.json` `411163292934ee1aa53ee4d422b1723a44402c492ea759e6e156ff9526a552c8`; `format_audit.json` `7c703f8e14585740f38867667b7fc1a976e743ea50d39e2caae8a7be29a400c7`; `intervals.json` `ebe3d5e1cd2edce50398b83de405e1f90fff451464bc485eba2384dd7b4968e4`; `runconfig.json` `f1bfdf04b77feb188bcbca5ed42c541ceb7cc58d05ca9c62f9f93619c3644c24`; `server_calls.jsonl` `7d8843520b23a12145d565a07aaa8e082f1cd3c6dafd5693c90dc15d222a6279`; and `artifact_manifest.json` `d14816f0a17d13448728418b0ae7fbe190d0cfee551be4a72c8a2db972159553`.
3. **Pinned scientific-module bytes.** The implementation may read but not edit the existing scientific library. The bytes recorded at the base and bound in the generated artifact are: `src/lossbench/eval/harness.py` `d4b58448ca31d1d6a3cf798aa0e22a1ad864055a21687f640a9e230e90e9a8ae`; `src/lossbench/eval/oracle_free_harness.py` `55d537e233411b197f66005be4cfeae52a203bfd1d3eda1220909f324afe5e7d`; `src/lossbench/util/strict_json.py` `80ecf83ab75981eedc820820b2a11f9604ee5914fcab9138f7c557c1cd4af619`; `src/lossbench/generate/__init__.py` `4854dfa45896d2e3d63de4ee2b30906b8af36b91b52a942b0d8a239607fdc7a6`; `src/lossbench/generate/prompt.py` `f029ca81364e4ba58cc9b14d46cd77ef6d65f29521823cc69165fc1b85cf7be8`; `src/lossbench/generate/reconciliation.py` `4b18b8624941a4b19aaaadb7f11c101081ea25f648c085d9877b4dad7fbdd24e`; `src/lossbench/generate/payment_repair.py` `2f978df489f8382f2f24e4a826ad53a0a5d591dca9c7fd78fbc1762077967fae`; `src/lossbench/generate/settlement.py` `02d29e9e60bec9749bcdb8b14138d448af6be67fbd27bc701e46285b1d1ced68`; `src/lossbench/extensions.py` `8116b998b88a7a731fc48ffabaf38dd76742056bbc1d195a41b273294ed1c669`; `src/lossbench/schema.py` `64886c58eecbb17801f7e1ef5f3b2fa6bbcbe9c0f1f04f4aab01c22e6b000b75`; `src/lossbench/metrics/h1.py` `fe29f10c052f915c1a2d9958da56ed34c7faff616951b578ae93deb1f6ede284`; `src/lossbench/scoring/format_audit.py` `9461a39eea530c5c20abec957d8dab3a1bbd48e3f4280adbecf59ab5e1fbcf11`; and `src/lossbench/scoring/h1_validity.py` `21b00148e3991bc28f7e4e58d3e095822d89a629196f7a98b6a7dd0e440cba24`. A byte mismatch stops the lane.
4. **Exactly three readings.** The readings are only `historical_extraction_v2` (the frozen scorer extraction reading and D008 answer predicate scored by the existing domain verifier, with committed D011 representation-lenient agreement facts copied only as cross-check provenance), `raw_exact_whole_text_json_v1_posthoc` (duplicate-key/nonfinite-rejecting strict whole-text JSON, root object required, scored directly by the existing domain verifier), and `oracle_free_contract_v1_posthoc` (the same exact parse, then existing `validate_output_contract` under canonical prompt-v2 schemas/required fields, with only contract-valid objects eligible for correctness). No fourth parser is authorized. `lossbench.admission.finance_v2_prompt_v3_output` and every finance-v2 prompt-v3 exact-byte admission object are forbidden inputs to this lane.
5. **Output schema and content ceiling.** The JSON schema id is exactly `lossbench.output-contract-sensitivity-doc.v1`. It may contain only schema/status, source path and exact input hashes/bytes, finance-v1 seed-7 prompt-v2 suite identity plus regenerated task-manifest/order hashes and row coverage, used parser/verifier module identities/hashes, the three readings' aggregate parse/admission/correctness counts and rates under the distinct labels required by the adjudication, first contract-failure reason counts for the oracle-free reading only, committed historical H1 verdict provenance plus modal-floor gate diagnostics, legacy regime status, custody boundary, nonclaims, and zero-inference deterministic provenance. It must hard-fail on hash/coverage/key/prompt-binding mismatch. It may not contain losses, USD, severity decomposition, calibration, token cost, runtime, bootstrap, confidence intervals, transition matrices, hidden-state fields, repeat fields, perturbation fields, row-level outputs, row-level answer vectors, prompt text, completion text, gold values, answer keys, or server timing/cost tables.
6. **Coverage binding.** Completion rows must number exactly 6,000 with exactly 3,000 per model arm; row keys must be exactly `arm`, `cost`, `error`, `failed_attempt_charge`, `finish_reason`, `prompt_sha256`, `provider_model`, `seed`, `step`, `task_id`, `text`, `text_was_string`, `token_usage`, and `usage_reported`; every row must have seed `1` and step `0`; there must be exactly one row per arm/task; every task must belong to the regenerated finance-v1 seed-7 prompt-v2 manifest; and every row prompt hash must bind to the regenerated prompt. `server_calls.jsonl` may be read only for row count/top-level key inventory as custody-schema evidence; discovery of response-body/content bytes stops the lane rather than upgrading custody.
7. **Modal-floor-only H1 diagnostic.** The only actual H1 result is the committed historical `not_observed` verdict copied with exact `intervals.json` provenance. For each post hoc reading the artifact may emit only the deterministic first modal-floor gate diagnostic `diagnostic_ineligible_at_modal_floor_no_h1_test` with committed modal-floor provenance when the strict pass-count inequality against the modal floor already blocks the pair. No post hoc H1 gate ladder, verdict, rescue, bootstrap, statistical test, interval, p-value, no-answer analogue, runner-error analogue, sensitivity recompute, or regrade is authorized. The labels `supported`, `not_observed`, `no_verdict`, and unqualified `ineligible` may never be emitted as new measurement verdicts; `not_observed` may appear only inside copied historical provenance.
8. **Ownership ceiling.** After this entry, one writer may touch only `docs/DECISIONS.md`, generated `docs/DECISIONS-INDEX.md` refreshed solely by `scripts/decisions_index.py`, `scripts/output_contract_sensitivity_doc.py`, `tests/test_output_contract_sensitivity_doc.py`, the two named derived artifact files, and exactly one added `Makefile` artifact-check integration line. No `src/lossbench` edit is permitted. No README, claims, paper, readme-number binding, metrics definition, CLI, output-admission, finance-v2, Lane1B, robustness, runner, proxy, harness, schema, cost, publication, stored-artifact, frozen-evidence, or existing derived-artifact file may be edited. If implementation cannot fit this ceiling or needs a scientific-library edit, the lane stops.
9. **Validation gates.** Before reliance the lane must run focused pytest for `tests/test_output_contract_sensitivity_doc.py`; `python scripts/output_contract_sensitivity_doc.py --check` regenerating both derived files byte-for-byte in a temporary directory; exactly one full `make validate`; and exactly one `make artifact-check` after the single Makefile integration line, with exact commands, exit codes, counts, and post-validation no-drift recorded in the implementation report. Validation success is not semantic acceptance or scientific evidence.
10. **Mandatory nonclaims.** The JSON, markdown, implementation report, and any later reference must state that this artifact is not robustness, perturbation, paraphrase, adversarial-transform, repetition, hidden-signal, severity-tail, or hidden-state evidence; not new inference, a fresh generation, an endpoint measurement, a model rerun, or endpoint-byte custody analysis; not raw HTTP response-byte analysis; not a new H1 verdict, H1 regrade, H1 rescue, bootstrap, statistical test, or confirmatory measurement; not current-regime pass@1 or headline evidence; not proof that either model generally can or cannot emit valid JSON; not evidence about strong models, model-family ordering, external finance validity, production readiness, human/expert agreement, calibrated USD, or economically useful deployment; not prompt-v3 exact-byte admission evidence; not a justification for retry, repair, schema recovery, parser replacement, output-admission integration, or robustness-lane substitution; and not a mutation, weakening, or reinterpretation of frozen evidence. Lenient extraction never upgrades strict evidence. Raw strict admission never erases historical protocol context. Parser sensitivity never restamps immutable legacy evidence.
11. **Terminal rules.** Stop rather than expanding if implementation cannot fit the ceiling; any `src/lossbench` edit appears necessary; exact hashes, coverage, prompt binding, or schema inventory fail; parser/current-contract semantics require a new versioned parser/verifier/contract; raw HTTP byte custody or prompt-v3 exact-byte admission is demanded; anyone requests excluded scientific content, robustness framing, output-admission integration, runner/harness changes, or publication integration inside this lane; publication integration cannot wait for separate clearance; the artifact cannot remain byte-stable and generated; ownership collides with another lane; stored outputs are used to tune any future measurement cohort, transform, threshold, estimand, admission semantics, label, ordering, or power claim; or semantic review rejects a load-bearing defect. If semantic rejection occurs after the artifact exists, the exact `.v1` artifact line is terminal: no correction child, silent patch, partial reuse, or reframed successor without fresh proportionality adjudication and a distinct versioned object.

## D083 (2026-12-13): freeze one public output-contract-sensitivity alignment lane

Written before any README byte of lane `public-output-contract-sensitivity-alignment-v1`, under the independent adjudication at `lossbench-public-sensitivity-adjudication.md` (round94 implementation wave 1) and the postpackaging serialization clearance naming exact base `9adb656177f16bb152049cdfa8ea2a4f21f7c354` with no competing writer. This entry changes no seed, task, prompt byte, verifier byte, scorer byte, frozen harness byte, stored completion, committed result artifact, measurement outcome, claim status, endpoint authorization, publication state, output-admission state, robustness state, finance-v2 state, Lane1B state, runner/proxy custody, packaging/release machinery, Makefile, or CI.

**Decision.**

1. **Scope and base.** Exactly one documentation-alignment lane, `public-output-contract-sensitivity-alignment-v1`, may integrate the canonical D081 parser-sensitivity artifact beside the legacy seed-7 README results table. The implementation base is exactly `9adb656177f16bb152049cdfa8ea2a4f21f7c354`. This is public-evidence alignment over already committed artifacts, never a measurement lane. The canonical sensitivity artifact bytes are pinned: JSON SHA-256 `384ee6aab7db1fd4c76bca7fac2f7f5e0052696fd71b856b041ea5fc6452e845`, markdown SHA-256 `b55e16dbf40642a9999d902c220c162e325d7d760b81035d638b1d44cb30d6c2`; this lane may never regenerate, patch, restamp, or reinterpret them.
2. **Content ceiling.** The README change is one compact paragraph or short block immediately after the extraction-leniency parser caveat and before the lookup/H1 narrative. It may only: link `derived-artifacts/output-contract-sensitivity-seed7/output_contract_sensitivity.md` and the companion JSON as zero-inference legacy parser-sensitivity documentation over stored logical decoded completion text, not endpoint bytes and not a measurement; label the seed-7 model rows immutable `legacy_understamped_replay` evidence with `pass1_eligible` false and `headline_eligible` false, without erasing, replacing, or regrading the copied committed historical H1 verdict `not_observed`; copy the raw exact whole-text JSON consequences exactly (Phi parses/admits zero of its 3,000 stored logical texts with `unschema_verifier_correct` count 0 and rate 0.0; Qwen parses/admits 3,000 of 3,000 with `unschema_verifier_correct` count 1,940 and rate 0.6466666666666666), preserving the distinct `unschema_verifier_correct` semantics and never presenting them as current-regime pass@1, raw endpoint-byte behavior, or model-capability evidence; copy only the authorized H1 gate facts (Phi count 0 does not strictly exceed modal-floor count 743, so the canonical artifact emits `diagnostic_ineligible_at_modal_floor_no_h1_test`; no H1 test, verdict, rescue, bootstrap, interval, p-value, statistical reanalysis, or regrade occurred; the only actual H1 result remains the copied historical `not_observed` verdict); optionally include one contextual sentence using only artifact-bound facts (cheap lookup above both model arms; the eval split has 309 CRITICAL tasks; both committed model arms have zero CRITICAL errors, so the CRITICAL error-loss tail is unexercised rather than validated, never claiming all 309 CRITICAL tasks expose any single exposure class); and end with compact nonclaims materially preserving D081 item 10. No second results table. Numeric literals must be normal prose, exactly artifact-bound in `docs/readme-number-bindings.json`; inline code may not hide quantities.
3. **Ownership ceiling.** Across the whole lane the writer may touch exactly: `docs/DECISIONS.md` (this one append-only entry), generated `docs/DECISIONS-INDEX.md` refreshed solely by `python scripts/decisions_index.py`, `README.md` (only the bounded Results-section insertion), `docs/readme-number-bindings.json` (additive exact bindings only), one new file `tests/test_public_output_contract_alignment.py`, and the external reports outside the repository. Explicitly unowned: Makefile, CI, `scripts/check_readme_numbers.py`, `scripts/output_contract_sensitivity_doc.py`, all existing tests, both sensitivity artifact files, all `artifacts/**`, `derived-artifacts/**` beyond reading, `experiments/**`, `results/**`, `data/**`, `src/lossbench/**`, `docs/CLAIMS.md`, `docs/paper/**`, `metrics/**`, packaging/release/output-admission/finance-v2/Lane1B/robustness/runner/proxy/harness/schema/cost files, `pyproject.toml`, and `uv.lock`. No Makefile or CI wiring is authorized or needed. If implementation cannot fit this ceiling, the lane stops terminally.
4. **Scanner and test anti-overreach.** The lane must not edit or weaken `scripts/check_readme_numbers.py` or its exclusion classes, must not hide quantitative prose inside inline code, must copy rates/counts without recomputation or rounding, and every added numeric literal must carry an exact additive binding to an already committed JSON field. The new test may assert localized adjacency, exact copied labels/counts/rates, artifact links, H1 non-verdict wording, the lookup/CRITICAL caveat if present, and absence of specifically forbidden overclaim phrases inside the insertion only; it must not scan unrelated public surfaces, treat lexical absence as scientific validation, or freeze a long duplicate copy of the artifact.
5. **Validation gates.** At the final commit the lane must record exact commands, exit codes, and counts for: `uv run pytest -q tests/test_public_output_contract_alignment.py tests/test_public_result_caveats.py tests/test_readme_numbers.py`; `uv run python scripts/check_readme_numbers.py`; `uv run python scripts/output_contract_sensitivity_doc.py --check` in check mode only, never write mode; exactly one full `make validate`; exactly one full `make reproduce`; post-validation `git status --short`, `git diff --exit-code`, and `git diff --cached --exit-code` all clean; and an evidence-mutation probe showing no diff in `artifacts/`, `derived-artifacts/`, `experiments/`, `results/`, or `data/`, with the sensitivity JSON/markdown bytes identical to their pre-lane canonical bytes. Validation success is machinery/documentation validation only, not semantic acceptance of any measurement, scientific evidence, external review, or permission to publish.
6. **Terminal rules.** Close rather than implement if any writer still owns a required shared surface; exclusive ownership cannot be established; implementation needs Makefile, CI, release-binding, scanner, existing-test, source, artifact, paper, claims, metrics, packaging, or evidence-surface changes; exact wording cannot fit beside the table without weakening H1, restamping legacy evidence, or presenting strict post hoc readings as current-regime evidence; numeric provenance requires a number absent from committed artifacts, recomputation, derivation, or rounding; semantic review finds a load-bearing defect in the `.v1` sensitivity artifact; anyone requests endpoint-byte custody, prompt-v3 exact-byte admission evidence, output-admission integration, robustness framing, a new H1 analysis, stored-output tuning, or current-regime promotion; or the CRITICAL/lookup sentence cannot remain exactly artifact-bound and non-exonerating. A terminal close leaves the D081 artifact intact and unintegrated and reopens nothing. No correction child, retry, push, pull request, merge, publication, network action, endpoint contact, inference, or model call is part of this lane.
7. **Nonclaims.** This lane must never claim or imply new inference, fresh generation, endpoint measurement, raw HTTP response-byte custody, model rerun, current-regime pass@1 evidence, headline evidence, a new H1 verdict/regrade/rescue/test, bootstrap or statistical evidence, robustness/paraphrase/adversarial/repetition/hidden-signal/severity-tail/hidden-state evidence, proof that either model generally can or cannot emit valid JSON, strong-model evidence, model-family ordering, external finance validity, production readiness, human/expert labels or agreement, calibrated USD, economically useful deployment, external replication, operator validation, publication approval, release authorization, score closure, or justification for retry/repair/schema recovery/parser replacement/output-admission integration. Lenient extraction never upgrades strict evidence. Raw strict admission never erases historical protocol context. Parser sensitivity never restamps immutable legacy evidence.
