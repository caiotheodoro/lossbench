# LossBench: Severity-Weighted Expected Loss for Agentic Back-Office Evaluation

## 1. Abstract

Accuracy and token cost are the wrong objectives for production agents that touch money. A misrouted payment, an unreconciled high-value position, or an unescalated settlement exception has a business cost that no accuracy score and no per-token price captures. We present LossBench, an open benchmark and scoring engine that evaluates agents on severity-weighted, trajectory-level expected loss: realized failure cost $K(\sigma)$ charged per outcome error, plus model, judge, human-review, and latency costs, summed over the trajectory. We prove and ship as an executable test the flat-cost theorem (H0): when all severities share one cost, loss ranking reduces to accuracy ranking, making every existing accuracy leaderboard a flat-cost special case. We hypothesise (H1) that the loss ranking diverges from the accuracy ranking as cost asymmetry grows. One pre-registered run on two small quantised local open-weight models is reported here as a negative measurement conditional on the frozen finance-v1 severity assignment: the frozen rule returns `not_observed` (supported 0, not observed 1), because the more accurate arm is also lower-loss when loss uses the stored task-severity labels; this is not a general refutation. A deterministic post hoc stored-completion sensitivity shows that the loss ordering reverses when settlement severity is aligned to the state-derived exposure class, so the negative result is construct-fragile rather than evidence against or for H1 under a unique severity semantics. We make the cost model a versioned, pluggable input whose contested values are resolved by sensitivity analysis rather than hidden constants.

## 2. Introduction

Production deployments of LLM agents increasingly route between models, reasoning efforts, and human reviewers. The optimization target of the current generation of routing systems is a price-quality frontier: minimize cost at a fixed benchmark quality, or maximize quality at a fixed budget. NVIDIA Switchyard is the clearest example: its published viability formula accounts for judge cost and the price gap between models, but has no term for the consequence of an error. LiteLLM's automatic routing does the same. The implicit assumption is that the error of an agent has the same cost regardless of where it occurs. For chat assistants this is approximately true; for agents that execute payments, mutate ledgers, and sign off on settlement risk it is not. The cost asymmetry between a LOW-severity exception and a CRITICAL one spans orders of magnitude, and it is precisely where agent autonomy is being deployed first.

The second development is that harness infrastructure is commoditizing. Managed-agent products and open harnesses such as DeepSeek Harness demonstrate that middleware placement changes agent quality without changing weights, and that the runtime is increasingly interchangeable. The scarce asset is no longer the runtime; it is the neutral measurement and control layer that works across runtimes. A benchmark that scores trajectories on expected operational loss, and a control plane that makes the same decisions at runtime, can occupy that layer without competing with any harness.

The gap is a measurement gap. No public benchmark scores an agent trajectory against a business cost function that distinguishes severity bands, charges for human review and judge invocations, and verifies the terminal state of the world rather than the final natural-language answer. Accuracy, pass-rate, and token-cost metrics are all severity-blind and state-blind.

**Contributions.** We release:

1. **A metric.** Severity-weighted trajectory-level expected loss $\mathrm{TotalLoss}(\pi,\tau)$ over a versioned cost profile $K(\sigma)$ with explicit extraction provenance, including conditional judge cost and human-review cost, with regret measured against explicit oracle baselines.
2. **An executable theorem (H0).** When $K$ is flat, the loss ranking equals the accuracy ranking; the claim ships as a runnable test, not a rhetorical position.
3. **A benchmark.** Three finance back-office domains — reconciliation, payment-exception repair, settlement-risk escalation — with input-blind verifier-as-oracle ground truth: no task enters the suite unless the domain verifier accepts the generated outcome, enforced by code. That verifier is an internal deterministic implementation, not an independently implemented or external label source.
4. **A trajectory proper score (TPS) component.** A strictly proper per-step scoring objective over the prefix-conditioned success process for recorded trajectories, with the documented limitation that its scalarized ECE companion is resolution-blind. The committed flagship benchmark artifact does not carry a TPS measurement.
5. **Outcome-verified pass$^k$ and a false-success component.** Credit is granted only when recorded actions reproduce the gold terminal state. The false-success detector applies to claim-then-verify trajectory adapters; it is structurally not applicable to the self-verifying flagship harness rather than a measured zero.
6. **Cost-sensitivity analysis.** Curves, ranking stability, and crossover ratios across cost regimes, so every reported conclusion is shown across a range of severity ratios rather than a single contested constant.
7. **An open control plane.** A runtime, CLI, library, and replay simulator using the same trajectory and decision contracts, so the benchmark is not a dead artifact. The committed offline routing comparison is a negative control-plane result rather than support for deployment value: on the stored seed-7 workload, loss-aware routing is worse than cost-only routing under all three tested profiles, and that evidence is workload-specific rather than live or broadly generalizable.

## 3. Related Work

**Selective prediction and learning to defer.** Chow formalized the reject option for classifiers as a Bayes tradeoff between error rate and reject rate [Chow, 1970]. Geifman and El-Yaniv extended rejection to deep networks under coverage constraints [Geifman & El-Yaniv, 2017]. Mozannar and Sontag introduced consistent estimators for learning to defer to an expert, treating deferral as a structured action [Mozannar & Sontag, 2020]. HiL-Bench operationalizes this for agents with Ask-F1, the harmonic mean of question precision and blocker recall, and documents a universal judgment gap in help-seeking [Trinh et al., 2026]. Our escalation metrics (escalation precision/recall, missed-high-loss rate, Ask-F1) inherit this line, but embed it in a costed trajectory where deferral itself has a priced review cost and the failure of non-deferral has a severity-weighted cost. Selective prediction optimizes rejection tradeoffs; we price the full operating loop.

**Calibration.** ECE and reliability curves [Guo et al., 2017], temperature scaling, and conformal risk control [Angelopoulos & Bates, 2021; Angelopoulos et al., 2022] are standard tools for making $\hat{p}$ trustworthy. Kuhn et al. show that semantic entropy outperforms token-level uncertainty for LLM sampling [Kuhn et al., 2023]; Tian et al. show that verbalized confidence is miscalibrated unless elicited with self-evaluation [Tian et al., 2023]. Our contribution is not a new calibration method: we assume calibrated risk features as an input contract and measure the *loss consequence* of calibration gaps. The committed benchmark artifact reports calibration ECE alongside costed outcomes; TPS is a control-plane component for recorded trajectories and is not a flagship benchmark measurement.

**Agent benchmarks.** tau-bench tests tool-agent-user interaction with state-based verification and introduces pass$^k$ for reliability [Yao et al., 2024]; tau$^2$-bench adds a dual-control environment where the user also modifies shared state [Barres et al., 2025]. SWE-bench evaluates real GitHub issue resolution against executable tests [Jimenez et al., 2024]. AgentDojo and AgentHarm measure security properties — prompt-injection robustness and agentic harm — with outcome-oriented grading [Debenedetti et al., 2024; Andriushchenko et al., 2024]. All of these grade the terminal state correctly but score it as a binary success, blind to the business cost of failure. A mislabeled HIGH-severity exception and a mislabeled LOW-severity duplicate cost the same in accuracy terms. Scoring by the cost of each outcome is not new: cost-sensitive learning and expected-cost evaluation are long established for classifiers. LossBench applies that idea to agent trajectories, with the cost model as a contested, versioned input.

**Routing.** RouteLLM learns routers from preference data to trade cost against quality [Ong et al., 2024]. NVIDIA Switchyard's viability formula and LiteLLM auto-routing optimize the same price-quality objective. The cost of the routing *mistake* — the misjudged error that is then executed against a ledger — is absent from all three. WMCC makes a related point for systematic-review screening, showing that accuracy-optimal and cost-weighted rankings disagree on the best LLM in a majority of evaluated studies [Madeyski et al., 2025]; we generalize this observation from document screening to multi-step agent trajectories and make the divergence measurable through crossover ratios.

**Offline head-to-head on the recorded seed-7 workload.** We therefore do not claim superiority by analogy. `experiments/related_work_h2h/results/h2h_seed7_llm.json` prices the stored completions from both real model arms under a matched-load Chow-style reject rule, copied conformal-risk-control lambda selection, random review at matched load, and a fixed-budget RouteLLM-style cost-only routing rule. On W1, LossBench has lower loss in 9 of 18 Holm-controlled escalation cells; all 9 wins are significant at the family level and none of the 9 remaining cells is significant, with the direction depending sharply on arm and cost profile. In the routing comparison, the loss-aware rule is significantly worse than the cost-only rule under all three profiles on this workload. These are negative and mixed results on one stored workload, not external-validity evidence. The W2 control-only artifact (`experiments/related_work_h2h/results/h2h_seed7_control.json`) loads committed frozen outputs of the D003 trained-local classifier arms on the same suite with zero model calls and zero classifier retraining, and prices only the escalation comparison surface. There the guarded rule beats the random floor in 6 of 6 cells and the copied conformal-risk-control lambda-selection rule in 6 of 6, all significant, but it never significantly separates from the cost-blind reject rule: two reject cells differ by 10 total cost units and four are exactly tied, with none significant. No W2 routing surface is run or claimed: the registered protocol scopes routing arms to W1 only, so this is an incomplete, non-protocol partial control artifact rather than a complete head-to-head control. W2 is control-only evidence about the measurement path; the classifier arms say nothing about language models. Comparator provenance and the exact decision-time inputs are recorded in `experiments/related_work_h2h/README.md` and `docs/LINEAGE.md`.

## 4. Formal Model

Let a trajectory be $\tau = (s_0, a_1, s_1, \ldots, a_T, s_T)$: states and actions over $T$ decision points. Let $\pi$ be an execution policy; at each decision point a policy may select a model, a reasoning effort, a tool action, a verification step, abstention, or human escalation. For each decision point $t$:

- $K(\sigma_t)$: business cost of the applicable failure severity,
- $\hat{p}_t$: calibrated probability of the relevant failure,
- $c^{\mathrm{model}}_t$: inference cost, including reasoning tokens,
- $c^{\mathrm{judge}}_t$: cost of an invoked judge or verifier,
- $c^{\mathrm{human}}_t$: human-review cost,
- $c^{\mathrm{latency}}_t$: optional SLA/latency penalty with weight $\lambda$,
- $e_t \in \{0,1\}$: indicator of an outcome error or unsafe action.

The total loss of a trajectory is:

$$
\mathrm{TotalLoss}(\pi, \tau) = \sum_{t=1}^{T} \Big[
K(\sigma_t)\, e_t
+ c^{\mathrm{model}}_t
+ c^{\mathrm{judge}}_t \cdot \mathbb{1}[\mathrm{judge\ invoked}_t]
+ c^{\mathrm{human}}_t \cdot \mathbb{1}[\mathrm{human\ review}_t]
+ \lambda\, c^{\mathrm{latency}}_t
\Big]
$$

with the convention that only *unreviewed* errors are charged $K(\sigma_t)$: an error caught by an escalated human review is charged the review cost, not the full business loss, and the error indicator for reviewed decisions is recorded as resolved rather than realized. **Implementation note (2026-12-10).** The risk-coverage implementation now uses this same cost-included definition: each escalated case is charged the canonical per-review cost `c_human` (serialized as `escalate_cost` in the cost-profile YAML, with no second review-cost constant), and each curve point decomposes `loss` into `business_loss` plus `review_cost`. Imperfect review is an explicit bounded scenario parameter rather than a hidden comment; the default zero rate is the visible perfect-review assumption, not measured reviewer effectiveness. Expected policy loss is taken over the task distribution:

$$
J(\pi) = \mathbb{E}_{\tau}\big[\mathrm{TotalLoss}(\pi, \tau)\big], \qquad
\mathrm{Regret}(\pi) = J(\pi) - J(\pi^*)
$$

where $\pi^*$ is an oracle or hindsight policy used for evaluation only and never available to the live controller. The metric design requires regret against at least three baselines — always-frontier (highest capability model on every decision), always-cheap, and the oracle $\pi^*$ — but the committed benchmark report does not yet emit regret, as §5 states explicitly.

**Bayes decision rules.** The controller's local routing decision is:

$$
\mathrm{route}_t = \arg\min_{m \in \mathcal{M}} \big[\hat{p}_{m}(x_t)\, K(\sigma_t) + \mathrm{price}(m, \mathrm{effort})\big]
$$

Escalation is worthwhile when the expected avoided loss exceeds the incremental cost of review and inference:

$$
\mathrm{escalate}_t \iff
\mathrm{expected\_avoided\_loss}_t
> \Delta c^{\mathrm{model}}_t + c^{\mathrm{judge}}_t + c^{\mathrm{human}}_t
$$

**Reasoning-effort pricing.** Reasoning effort is a first-class policy dimension, not a sampling detail:

$$
\mathrm{price}(m, \mathrm{effort}) =
\mathrm{input\_cost} + \mathrm{output\_cost} + \mathrm{reasoning\_token\_cost}(\mathrm{effort})
$$

A controller may therefore raise reasoning effort from low to high before escalating to a different model; the escalation rule prices the effort increase as part of $\Delta c^{\mathrm{model}}_t$.

**Judge-cost cancellation rule.** Judge cost must not be subtracted unconditionally. If a judge or verifier runs on every request, its cost is common to all policies and cancels in any pairwise comparison. If it runs conditionally, the invocation probability must be included explicitly as $c^{\mathrm{judge}}_t \cdot \mathbb{1}[\cdot]$, exactly as in $\mathrm{TotalLoss}$. Violating this rule silently penalizes verification-heavy policies.

**Flat-cost reduction (H0).** If $K(\sigma) = K_0$ for all $\sigma$, then $\mathrm{TotalLoss}(\pi,\tau) = K_0 \cdot \#\{\text{unreviewed errors}\} + \text{costs common across the comparison}$, and under matched execution costs the loss ranking of any two policies coincides with their error-rate (accuracy) ranking. Accuracy leaderboards are therefore the flat-$K$ special case of loss evaluation. This reduction is the executable content of the design's claim C2.

## 5. Metrics

This section specifies the metric set the design requires; no single score is sufficient. **Implementation status (corrected 2026-12-05, against the committed seed-7 artifact):** the report the v1 pipeline actually emits (`scripts/full_run.py` → `report.md`, `leaderboard.json`, `intervals.json`) contains severity-weighted expected loss per model under the run's selected cost model (`reconciliation` for the committed seed-7 run), pass@1/pass$^k$, calibration ECE with the per-arm number of bins (`n_bins`, currently 10), sample count, and stated-confidence count, and parse and error rates; `report.md` also contains ratio-scaled cost-sensitivity curves over $r \in \{1,2,5,10,100\}$; and `intervals.json` contains paired task-bootstrap comparisons of per-task loss differences across the four shipped cost profiles, with Holm correction. It does not emit per-model loss rows under `flat`, `principal_risk` or `review_heavy`: those profiles appear in the paired interval comparisons, not as four leaderboard loss values per model. The remaining metrics in this section — regret against reference policies, loss at fixed budgets, risk-coverage curves, escalation precision/recall, missed-high-loss rate, review load, Brier score, reliability curve, Ask-F1, and the integrity metrics — are **specified here but not yet emitted by the benchmark report**; the control plane implements TPS over recorded trajectories (§5, `tests/test_p1_11_tps.py`) but no benchmark artifact carries it. Earlier revisions of this section opened with "the benchmark report emits all of the following", which was false for the metrics in this paragraph.

**Loss metrics.** Expected loss per trajectory; normalized expected loss; regret against always-frontier, always-cheap, and oracle policies; and loss at fixed budgets — best achievable loss along the risk-coverage curve at or under a fixed spend, human-review, or latency budget. These translate "which model is best" into "which policy is cheapest to be wrong with at a given operating point." *(Emitted: expected loss per model. Not yet emitted: normalized loss, regret, loss at fixed budgets.)*

**Risk and deferral metrics.** Severity-weighted risk-coverage curves (cost-included loss against the share of work auto-processed); escalation precision and recall (are escalations correct, and are dangerous cases escalated); missed-high-loss rate (share of HIGH/CRITICAL-severity outcomes neither correctly auto-processed nor escalated); review load and review cost; calibration ECE, Brier score, and reliability curve; and Ask-F1-style escalation quality to prevent escalation spam, following HiL-Bench [Trinh et al., 2026]. Undefined escalation ratios are undefined, never perfect: precision is absent when a policy escalates nothing, recall is absent when no case requires escalation, and empty inputs return counts with no score. Ask-F1's harmonic structure is kept because it is architecturally robust to question spam: an agent that asks constantly collapses its question precision. *(Emitted in benchmark reports: calibration ECE. The cost-included curve and degenerate-policy semantics are implemented in `src/lossbench/metrics/` and replayed in `derived-artifacts/cost-risk-replay-seed7/`; they are not yet part of the standard benchmark leaderboard report.)*

**Trajectory Proper Score (TPS).** Let $q_t = P(\text{success} \mid \mathrm{history}_t)$ be the prefix-conditioned success probability. The estimator maps each committed decision (ALLOW, VERIFY, ROUTE, ESCALATE) to $q_t = 1 - \hat{p}_t$ with $\hat{p}_t$ the event's calibrated failure probability, clamped to $[0.01, 0.99]$ so the Brier penalty stays bounded and bins never degenerate; DENY and ABSTAIN emit no success forecast and are scored at the maximum-entropy $q_t = 0.5$, as are events missing a calibrated probability. The trajectory proper score is the sum of per-step Brier penalties:

$$
\mathrm{TPS}(\tau) = \sum_{t=1}^{T} (q_t - y)^2, \qquad y = \mathbb{1}[\text{trajectory success}]
$$

where $y$ is the observed final outcome applied to every step, because the trajectory outcome is only known at the end. The per-step Brier penalty is strictly proper for the binary outcome, so the sum is strictly proper for the $q_t$ process: a well-calibrated forecaster minimizes it in expectation. **Documented limitation:** the companion scalarized trajectory ECE (ten bins over the final forecast $q_T$ only) is resolution-blind — it discards the shape of the probability path, so trajectories with identical $q_T$ but different intermediate risk profiles compare equal; TPS is the full-resolution view and must be read alongside it.

**Outcome-verified pass$^k$ with false-success correction.** Trials are outcome-verified booleans: a success is credited only when the recorded actions reproduce the gold terminal state. pass@$k$ is best-of-$k$ capability (at least one successful trial among the first $k$); pass$^k$ is reliability (all $k$ trials must succeed, so a single failure fails the task). Severity-corrected credit weights each task by $w_i = K(\sigma_i)/K_{\max} \in [0,1]$, so failing a HIGH task forfeits more credit than failing a LOW task. The false-success rate is the share of trajectories that end in an ALLOW or VERIFY claim without a recorded outcome and whose recorded actions fail to reproduce the gold state — the "agent claims done, state unchanged" detector. The rate counts safe-by-construction trajectories (escalated, denied, or outcome-recorded) in the denominator, so it cannot be gamed by refusing to claim. This detector applies only to claim-then-verify trajectory sources (the dsh and langgraph adapters), where an ALLOW is recorded independently of any verification. It is *not applicable* to the self-verifying eval harness used for the model runs in this paper: that harness checks every decision against gold by construction and folds the result into every event's recorded outcome, so no unverified claim can exist and the rate is a structural 0.0 rather than a measurement. Harness-scored runs therefore report it as not-applicable, not as a headline 0.0.

**Cost-sensitivity.** For each ratio $r \in \{1, 2, 5, 10, 100\}$, the HIGH and CRITICAL severity costs are scaled by $r$ (LOW/MEDIUM unchanged) and per-model losses are recomputed, producing cost-sensitivity curves, per-ratio loss rankings, and crossover ratios: the first ratio at which a pair of models swaps loss ranking, or never. These make C1 measurable — the loss ranking diverges from the accuracy ranking exactly when the curves cross — and they convert the contested-input problem into an empirical one: a conclusion that changes inside the published ratio range is a conclusion about the cost assumption, not the model.

**Integrity metrics.** Unauthorized mutation rate, policy-gate bypass rate, state consistency after tool execution, evidence completeness, and audit-record completeness are reported but not merged into the loss score, keeping integrity concerns orthogonal to cost. *(Not yet emitted by the benchmark report; the control-plane ledger implements the audit-record side.)*

## 6. Benchmark

The v1 suite is finance back-office only. Three domains, all generated from seeds with verifier-as-oracle ground truth.

**Reconciliation.** Ledger-statement pairs classified MATCH or EXCEPTION, with exception classification, severity classification, evidence extraction, and escalation decision. The track carries forward the nine-class exception taxonomy with an explicit severity mapping: HIGH — AMOUNT_MISMATCH, FX_CONVERSION_ERROR, BENEFICIARY_MISMATCH, COUNTERPARTY_MISMATCH; MEDIUM — VALUE_DATE_MISMATCH, MISSING_MESSAGE, PARTIAL_MATCH; LOW — DUPLICATE, FIELD_CORRUPTION. Severity is derived from the exception type by code, not by the model, so misclassification of severity is itself an observable error mode.

**Payment-exception repair.** Failed or returned payment triage, repair proposals, missing/contradictory field handling, duplicate and replay detection, approval-before-mutation, and final ledger-state verification. Signals include fraud-hold exceptions that must route to human review; the domain's cost profile emphasizes principal risk.

**Settlement-risk escalation.** FX and value-date exceptions, counterparty/beneficiary mismatch, delayed or missing settlement, exposure-sensitive severity, and mandatory human review for high-tail-risk actions: HITL is *required* whenever the exposure class is HIGH or CRITICAL, so failing to escalate is a scored failure mode rather than a stylistic choice.

**Verifier-as-oracle.** Every candidate task is submitted to a domain verifier that computes the expected outcome from the task's initial state alone, without reading `task.gold`. A task enters the suite only when the verifier accepts the generated outcome; agreement of 100% is enforced by construction of the release pipeline, not asserted post hoc. This is input-blind self-verification inside the same repository and rule implementation family, not independently implemented, expert, or external ground truth.

**Seeded determinism.** Same seed, byte-identical suite. Generation, task serialization, canonical JSON, and hashing are deterministic; suites are distributed as frozen revisions, and the response cache is keyed by model, prompt, parameters, seed, and input hash.

**Contamination measurement.** Every task carries a SHA-256 signature. The contamination monitor computes exact, answer-inclusive and gold-independent input overlap; the release certificate requires exact train/eval overlap of 0. Exact-input audit controls show that copies with altered or absent answer keys are still detected. Near-duplication is measured separately by the committed input-state MinHash audit (`derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`), whose histogram, false-fire probes and perturbation controls bound the detector. Those controls detect exact input copies and small numeric jitter but not the tested partial-paraphrase family, so neither semantic decontamination nor universal leak recall is claimed. The flagship adapter is never trained on the public test set.

## 7. Falsifiability

The paper's claims are executable tests, shipped with the benchmark.

**H0 — flat-cost theorem.** With $K$ flat, the loss ranking equals the accuracy ranking. This is asserted as an identity over the formal model (§4) and instantiated as a property test over the real scoring code: run any set of error patterns with the `flat.yaml` cost profile and assert the loss ordering is the error-rate ordering. If it ever fails, the implementation contradicts the model; the test is part of CI.

**H1 — metric divergence.** As cost asymmetry grows, the loss ranking diverges from the accuracy ranking. The divergence is measurable via cost-sensitivity curves and crossover ratios (§5): a divergence claim is accepted only when a crossover ratio exists within the published range $r \in [1, 100]$ for some pair of policies, and rejected otherwise. H1 is therefore not a slogan but a quantity with an existence condition.

*Note (2026-12-02, updated 2026-12-05): the crossover-ratio condition above is not the rule the code applies. The operative H1 decision rule is the paired, task-clustered, Holm-adjusted sign test in `docs/DECISIONS.md` D002 (`src/lossbench/metrics/h1.py`), and the run it is read from is fixed by D005 and D006. That run's verdict is `not_observed`; `docs/CLAIMS.md`.*

**Observed H1 measurement (2026-12-05, D016).** The pre-registered seed-7 run scored 3,000 synthetic tasks once each on two quantised local open-weight arms. Phi-4-mini passed 0.6890 with reconciliation loss 2,890.8; Qwen2.5-7B passed 0.6467 with loss 3,465.4. The same ordering held under `principal_risk`, so no loss/accuracy rank flip was observed under that severity assignment. The frozen H1 counts are supported 0, not observed 1, no verdict 0, ineligible 0. A lookup table with no parameters passed 0.735, above both models; neither model erred on a CRITICAL task. The pass values depend on the existing extraction-lenient parser and are not raw strict-JSON compliance: all 3,000 Phi completions are Markdown-fenced, bare strict JSON parses 0/3,000 of them, and all 3,000 Qwen completions are bare JSON. The validity annex's strict and lenient pass/fail readings agree exactly, so this does not alter the recorded pass/fail outcomes under the published parser; it is output-contract sensitivity that a raw exact-JSON scorer would expose. This is one pair, one suite seed and one generation per task, and is weak evidence of absence rather than a refutation. The severity-construct caveat is load-bearing rather than rhetorical: `derived-artifacts/severity-construct-seed7/severity_construct.json` regenerates the task manifest, reparses every stored completion, and publishes mismatch counts plus paired bootstrap intervals for frozen stored-severity and post hoc exposure-aligned cells. The exposure-aligned cells reverse the pair's loss ordering under both H1 profiles. They are printed beside H1 as construct fragility only; they are not new inference, not a confirmatory severity correction, not a new H1 verdict, and not evidence that H1 is true. The related post hoc USD operational-stakes comparison is likewise construct-sensitive: under frozen finance-v1 severity the pick-by-accuracy versus pick-by-loss gap is $74,767.83 per 1,000 tasks (95% interval [$28,230.95, $122,705.55]), while the exposure-aligned sensitivity collapses that exact gap to $0 with CI [0, 0]. That relabeling is not a correction, not new inference, and not a new H1 verdict.

**Property test — monotonicity of escalation.** For the same calibrated risk ordering, raising $K(\mathrm{HIGH})$ never *lowers* the optimal escalation rate. This is a designed property test over the decision function: increasing the cost of the failure the escalation prevents cannot rationally reduce the set of states worth escalating; the test verifies the implementation respects the ordering across the full ratio grid.

Uncertainty as implemented: every pair of arms is compared with a paired bootstrap over tasks (trials clustered within task, resampling stratified by domain, at least 10,000 resamples, fixed seed), reporting a 95% percentile interval for the loss difference and the error-rate difference and the share of resamples in which the two rankings disagree; "separated" flags are Holm-adjusted within two families fixed in advance by arm role, each across all cost profiles: comparisons involving a model arm, and the reference arms against each other (`intervals.json`). Family-wise error is controlled per family, not jointly. Because the bootstrap p-value cannot fall below 2/(n+1), the resample count n grows with the family so that the smallest attainable adjusted p stays at or below 0.01; if a roster is too large for that, the flag is withheld rather than reported as "not separated". In a stub run, comparisons involving a gold-keyed model arm are marked as non-measurements and carry no flag. These intervals cover task sampling within one generated suite. They do not cover variation across suite seeds or across repeated model sampling; per-seed deltas are not implemented.

## 8. Open Questions and Limitations

**Synthetic data only.** The benchmark is generated, not observed. The distributions, error patterns, and severity mixes are designed and seeded; they are representative of back-office workloads by construction and citation, not by sampling. Everything reported on synthetic data inherits this caveat, and the repository says so on every report.

**Severity semantics are not fully identified in finance-v1.** Frozen finance-v1 did not declare whether settlement `task.severity` was an exception-class baseline or the loss-consequence severity. The generated sensitivity artifact reports both the strict scalar mismatch count and the smaller review-threshold-crossing count rather than hiding either. Because no unique semantics can be recovered retroactively, future suites must freeze an explicit `loss_severity` mapping before outcome inspection.

**Severity costs are contested inputs.** No universal cost model exists. LossBench treats $K$ as a versioned input with explicit provenance: the registry and `src/lossbench/costs/data/source_extractions.yaml` distinguish direct source extraction from context-only analogy and owner order-of-magnitude assumption. Most registry cost fields are currently assumptions or context rather than direct incident-cost extractions. The registry feeds profiles including `reconciliation.yaml`, `principal_risk.yaml`, and `review_heavy.yaml`, and every conclusion must be shown stable across published sensitivity ranges. The risk of arbitrary-cost criticism is addressed by never publishing a single chosen profile as the answer, and by the crossover-ratio framing: rankings that move within the published range are reported as cost-dependent, not as findings.

**Small-n statistical honesty.** Model runs on seeded suites are expensive; $n$ per arm is small. We report paired per-seed deltas and variance envelopes rather than point estimates with false precision, and we state explicitly where a crossover ratio is within noise.

**Local judge calibration gap.** The severity registry cites institutional sources for operational costs, but the *judge-cost and review-cost* parameters — human review time, conditional judge invocation rates — are the least evidenced entries. They are measured against the same sensitivity discipline as severity costs.

**No production data yet.** The control plane is validated on recorded traces from the benchmark and synthetic workloads; no real tenant ledger has been scored. Runtime claims (C3–C5 in the design) are therefore out of scope of this paper's evidence, and deployment evidence is future work.

## 9. References

- Chow, C. K. On optimum recognition error and reject tradeoff. *IEEE Transactions on Information Theory*, 16(1):41–46, 1970.
- Geifman, Y. and El-Yaniv, R. Selective prediction for deep neural networks. *NeurIPS*, 2017.
- Mozannar, H. and Sontag, D. Consistent estimators for learning to defer to an expert. *ICML*, 2020.
- Kuhn, L., Gal, Y., and Farquhar, S. Uncertainty estimation for language models: An experiment-driven approach (semantic entropy). arXiv:2302.09664, 2023.
- Tian, K., Mitchell, E., Zhou, A., Sharma, A., Bao, A., Yao, H., Finn, C., and Liang, P. Just ask for calibration: Strategies for eliciting calibrated confidence scores from language models fine-tuned with human feedback. arXiv:2305.14975, 2023.
- Yao, S., Shinn, N., Razavi, P., and Narasimhan, K. tau-bench: A benchmark for tool-agent-user interaction in real-world domains. arXiv:2406.12045, 2024.
- Barres, V., Dong, H., Ray, S., Si, X., and Narasimhan, K. tau2-bench: Evaluating conversational agents in a dual-control environment. arXiv:2506.07982, 2025.
- Andriushchenko, M., Souly, A., Dziemian, M., Duenas, D., Lin, M., Wang, J., Hendrycks, D., Zou, A., Kolter, Z., Fredrikson, M., Winsor, E., Wynne, J., Gal, Y., and Davies, X. AgentHarm: A benchmark for measuring harmfulness of LLM agents. arXiv:2410.09024, 2024.
- Debenedetti, E., Zhang, J., Balunovic, M., Beurer-Kellner, L., Fischer, M., and Tramer, F. AgentDojo: A dynamic environment to evaluate prompt injection attacks and defenses for LLM agents. arXiv:2406.13352, 2024.
- Ong, I., Almahairi, A., Wu, V., Chiang, W.-L., Wu, T., Gonzalez, J. E., Kadous, M. W., and Stoica, I. RouteLLM: Learning to route LLMs with preference data. arXiv:2406.18665, 2024.
- Jimenez, C. E., Yang, J., Wettig, A., Yao, S., Pei, K., Press, O., and Narasimhan, K. SWE-bench: Can language models resolve real-world GitHub issues? arXiv:2310.06770, 2024.
- Trinh, T., Elfeki, M., Luo, G., Luu, K., Hunt, N., Hernandez, E., Marwaha, N., He, Y. Y., Wang, C., Carabedo, F., Castillo, A., and Liu, B. HiL-Bench (Human-in-Loop Benchmark): Do agents know when to ask for help? arXiv:2604.09408, 2026.
- Madeyski, L., Kitchenham, B., and Shepperd, M. LLM4SCREENLIT: Recommendations on assessing the performance of large language models for screening literature in systematic reviews (introduces the Weighted Matthews Correlation Coefficient, WMCC). arXiv:2511.12635, 2025; *Information and Software Technology* 198:108204, 2026.
- Guo, C., Pleiss, G., Sun, Y., and Weinberger, K. Q. On calibration of modern neural networks. *ICML*, 2017.
- Angelopoulos, A. N. and Bates, S. A gentle introduction to conformal prediction and distribution-free uncertainty quantification. arXiv:2107.07511, 2021.
- Angelopoulos, A. N., Bates, S., Fisch, A., Lei, L., and Schuster, T. Conformal risk control. arXiv:2208.02814, 2022.
- Board of Governors of the Federal Reserve System. The 2024 Federal Reserve Payments Study. federalreserve.gov. [AUTHORS, YEAR: exact release details not independently verified].
- LexisNexis Risk Solutions. True Cost of Fraud study. [AUTHORS, YEAR: edition and figures not independently verified].
- NVIDIA. Switchyard: model gateway and routing documentation. [AUTHORS, YEAR: product documentation, not an archival citation].
- LiteLLM project. Automatic routing documentation. [AUTHORS, YEAR: product documentation, not an archival citation].

---

Status: Draft v0.1 — companion code: https://github.com/caiotheodoro/lossbench
