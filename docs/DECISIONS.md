# Decisions

Dated entries for choices that change what a run measures or how a result is
read. An entry is written before the result it governs is seen. Where that
was not possible the entry says so and the result is labelled post hoc.

Status of the hypothesis these serve: H1 is `unmeasured` (`docs/CLAIMS.md`).
Nothing below changes that.

## D001 (2026-12-02): one escalation rule for the engine, the replay and the fit

**Before.** `PolicyEngine` escalated on three conditions (no P(error) on a
HIGH/CRITICAL request; `p * K(severity) > escalate_cost`; `p >= threshold`).
`ReplayLab` priced only the first and third, and `fit_escalation_threshold`
only the third. A replay could therefore report a loss for a policy the
engine would not execute, and a fitted threshold was optimal for a rule
nobody runs.

**Decision.** The engine's rule is kept as it was and moved to
`lossbench.policy.escalation.escalation_verdict`. The replay and the fit now
call it. P(error) is read through `schema.p_error_or_none` everywhere, which
now also accepts NumPy real scalars (it used to turn `numpy.float32(0.3)`
into "no estimate").

**What changes.** Replay losses and fitted thresholds under profiles where
the expected-loss guard fires. Under `principal_risk`
(K = 1/10/1000/100000, escalate cost 1) the guard escalates any HIGH case
with p > 0.001 and any CRITICAL case with p > 0.00001, so the threshold has
little left to decide there. That is the engine's existing behaviour, now
visible in the replay.

**Open for the maintainer.** Which rule is the right one was not decided
here; only that there is one. Dropping the guard (threshold only) is a
one-function change in `policy/escalation.py` and would move the engine, the
replay and the fit together. `tests/test_escalation_predicate.py` would need
its guard cases updated.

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
  only purposes are parse rate and cost per call. It is the train seed, is
  never scored for H1 and its results do not choose the arms.
- Stop rules: `--max-cost` set before the run. A budget stop ends the run
  (`BudgetExceeded` now propagates out of the harness instead of being
  recorded as a failed trial). The artifact is then marked `partial` and is
  not read for H1 (`tests/test_claims.py`).
- Verdict: the `h1` block of `intervals.json`, read as written in D002.
  With two arms the family is 2 tests.
- Reporting: whatever the verdict, including `no_verdict`.

Effort for this run is in `experiments/h1_control/README.md`, with each
figure marked observed or estimated.
