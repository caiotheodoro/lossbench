# Decisions

Dated entries for choices that change what a run measures or how a result is
read. An entry is written before the result it governs is seen. Where that
was not possible the entry says so and the result is labelled post hoc.

Status of the hypothesis these serve: H1 is `unmeasured` (`docs/CLAIMS.md`).
Nothing below changes that.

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
error rate.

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

