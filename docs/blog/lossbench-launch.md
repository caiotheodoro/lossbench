# The metric nobody owns: expected loss for agents that touch money

Last year a separate project reported a 1.7B model fine-tuned on a laptop for financial reconciliation, and wrote down why the scoreboard everyone was using was the wrong one. Those prior-project figures are **NOT_VERIFIED-here** unless independently opened and cited. That post ended with a claim I couldn't yet prove at system scale: severity-weighted expected loss, not accuracy and not token price, is the objective that matters for agents that touch money. LossBench is the attempt to make that claim measurable, auditable, and usable. This post is the launch writeup: what we built, the numbers we're anchoring to, and the parts that are still honestly open.

## The hook: Switchyard's formula has no error-cost term

NVIDIA's Switchyard benchmark is the cleanest current example of what the routing industry optimizes. NVIDIA's reported flagship-workload figures — 93% of calls routed to a 30B open model, 10.4% of spend, 74% lower cost, and a 6-point accuracy hit against the frontier model — are external figures marked **NOT_VERIFIED-here** unless the primary source is opened and cited. If accurate, the numbers are stark. The framing is where the problem lives.

Switchyard's viability formula accounts for judge cost and for the price gap between models. It never accounts for the consequence of a wrong answer. Read the formula again and you'll find what's missing: a `K`, a cost-of-being-wrong term, multiplied by the probability of an error. Their scoreboard answers "how cheaply can I keep accuracy acceptable." For an agent that routes a wire transfer, mints a settlement entry, or files a repair against a live ledger, the question the operator actually asks is "how much money does my agent's mistake cost me, after review?" Those are different questions, and when errors have asymmetric costs, they rank policies differently.

That's the gap LossBench exists for. Accuracy and token price are real quantities, but for money-touching agents they are inputs to a cost equation, not the equation itself.

## The thesis: expected loss is the objective nobody owns

Here's the full claim, the one we're building the public benchmark around:

> A production agent should estimate the cost of being wrong, choose an execution strategy, stop before irreversible harm, escalate when appropriate, and produce evidence that the policy worked.

Concretely, expected loss per trajectory, with three adjectives, each of which is a design decision:

- **Severity-weighted.** A missed amount mismatch on a $2M wire is principal at risk. A duplicate is a rebook at worst. Scoring both as one "error" is not a measurement, it's a choice to ignore the difference that determines the business outcome.
- **Calibrated.** The agent's `p̂` must be a probability, not a vibe. Escalation decisions only make sense with calibrated risk.
- **Trajectory-level.** The unit of measurement is the whole trajectory — classify, verify, propose, mutate, verify again — and its final state, not the last natural-language answer.

Now the honest special case, because we want to be falsified if it doesn't hold. When all severities have equal cost — flat K — expected-loss ranking reduces exactly to accuracy ranking. Your current leaderboard is the flat-cost special case of our metric. We don't argue with it; we ship it as an executable test (`test_flat_cost_theorem.py`), so if the mathematics is wrong, the test fails and we fix it.

## What we built

The benchmark covers three finance back-office domains: reconciliation (carrying forward ReconForge's nine-class exception taxonomy and severity scheme), payment exception repair, and settlement-risk escalation. Every task is generated from a seed, verified, and scored. The properties we require of the benchmark itself are enforced by code:

- **Verifier-as-oracle.** An input-blind domain verifier computes the expected outcome from the task state alone, never reading `task.gold`. No task is accepted unless verifier and generator agree: 100% agreement, by construction, with a self-check loop that throws out and regenerates disagreeing candidates. This is internal deterministic self-verification, not an independently implemented, expert, or external label source.
- **Seeded determinism.** Same seed, byte-identical task suite, every time. The honest variance in results comes from the sampling marginal at inference, not from the benchmark.
- **Contamination monitoring.** The monitor computes exact SHA-256 task signatures, an answer-inclusive signature, and a gold-independent input-state signature. A newly generated run certificate compares train against the suite the run actually scored and fails when exact or answer-inclusive overlap appears. These signatures are exact/whitespace-normalised structural checks, not semantic paraphrase detection. Near-duplication is measured rather than assumed absent: the committed audit at `derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json` uses stdlib MinHash over canonical input state (5-character shingles, 128 permutations, coefficient seed 11, threshold 0.8). For the shipped public split it reports 231 of 3,000 eval rows whose nearest train input-state similarity reaches 0.8. That is a bounded similarity measurement, not proof of copying and not semantic decontamination: shared generator schema can create legitimate similarity. The same artifact's synthetic probes measure a false-fire rate of 0.0 on 36 independent clean probes, detect exact and numerically jittered input copies at 1.0, and detect 0.0 under the tested partial-paraphrase perturbations. The digit-masked template-twin rate is reported as a number, not a verdict.
- **Outcome-verified pass^k and a false-success component.** A trajectory counts as successful only if the final ledger state is what the verifier says it should be. An agent that says "fixed it" and leaves the state wrong is not a success — it's the worst kind of error, because it looks like a win. The false-success detector is implemented for claim-then-verify adapter trajectories; it is structurally not applicable to the self-verifying flagship harness, so the flagship artifact does not carry it as a measurement.
- **Trajectory Proper Score.** A scoring implementation that is proper over recorded control-plane trajectories: you can't game it by hedging, and calibration is scored, not assumed. The committed flagship benchmark artifact does not carry a TPS measurement.
- **Cost-sensitivity analysis.** Every report shows how rankings change as severity cost ratios change. Where the ordering flips as K ratios move, that flip is a finding, not an edge case to bury.

## The control plane: record, calibrate, decide, escalate, replay

The benchmark is the measurement; the control plane is what turns the measurement into operating decisions. It's a thin layer over instrumented harness code — CLI decision/replay commands, Python middleware, library-assisted OpenAI-compatible capture, OpenTelemetry recorder — consuming and producing one stable event contract. There is no zero-code `lossbench proxy` command.

The loop is: **record** every decision as an append-only, hash-chained ledger event; **calibrate** risk features against resolved outcomes; **decide** with a Bayes-optimal rule — route to the model minimizing `p̂·K + price`, escalate when expected avoided loss exceeds review cost; **escalate** through durable review workflows with SLAs; and **replay** policies offline.

The flagship demo is the replay step: re-run last month's workload under a different risk policy. Flip a threshold, replay the recorded events deterministically — zero LLM calls, because the decisions were already made and recorded — and read the counterfactual: total cost before and after, review load before and after, per-case differences. Replay keeps the documented LOW default only when severity is absent; a present malformed or explicit-null severity fails closed. Its default perfect-review correction is an explicit scenario assumption, and `review_miss_rate` is a sensitivity input rather than measured human-review effectiveness. That turns "should we tighten the escalation threshold?" from a debate into a report. The ledger is hash-chained, and `verify()` recomputes the chain to detect edits to retained events; it does not by itself detect truncation or a wholesale rewrite without an external head anchor.

One design rule keeps this from becoming marketing: cost models are versioned, pluggable inputs with machine-readable extraction provenance, and conclusions are always shown across a K range, never at one K. `K` is a versioned input to the benchmark, not a hidden constant. The report tells you where the answer holds and where it changes.

## Cost anchors and provenance

None of this is usable without numbers, and numbers are the contested part, so the anchors are published in an open registry with sources and a separate machine-readable extraction ledger (`src/lossbench/costs/data/source_extractions.yaml`). Ten entries so far, order-of-magnitude. The ledger is deliberately conservative: the ACH credit average below is the only current direct source-field extraction; the other numeric fields are explicitly context-only analogies or owner order-of-magnitude assumptions unless the ledger says otherwise.

- **Misposted ACH credit:** typical $3,881 — the average ACH credit value directly extracted from the Federal Reserve Payments Study 2024 and used as a transaction-value anchor, not a measured correction cost; the low/high correction-cost endpoints are owner assumptions.
- **Misrouted wire:** typical $5M, range $1M–10M — context-informed owner assumptions. The opened Fedwire service overview supports large-value payment context but does not state these exact incident-cost numbers.
- **Fraud multiplier:** $3.75 of total cost per dollar of direct loss, range 2.5–5.0 — owner order-of-magnitude assumptions, not direct extraction from the cited fraud source.
- **AML false-positive review:** $3–10 per analyst review — owner order-of-magnitude assumptions. Treat review load as a contestable cost input, not a validated actuarial rate.
- **Missed SAR:** $1M–100M regulatory penalty exposure — owner order-of-magnitude assumptions; the cited enforcement source was not usable as exact numeric extraction for this range.
- **Settlement failure:** up to the $1B high bound — a context-only analogy informed by aggregate large-value FX turnover, not an extracted failed-settlement incident cost.

The caveat is deliberate: these are public, order-of-magnitude inputs, not actuarial values, and most are not direct numeric extractions. The registry and provenance sidecar say so entry by entry and invite you to contest them with your own ledger. The benchmark ships multiple cost profiles — flat, reconciliation, principal-risk, review-heavy — and your own YAML drops in.

## What's still open

Keeping the negative results, as before:

- **All data is synthetic.** There is no production financial data in the benchmark. The methodology is the subject; the claim is that the measurement is defensible, not that synthetic severity equals real financial loss. That equivalence is explicitly out of scope and we will not pretend otherwise.
- **Severity costs are contested inputs.** The registry anchors are public and carry explicit extraction provenance, but many are context-only analogies or owner assumptions, and "the cost of a misposted ACH" is not a physical constant. This is why every conclusion is shown across a K range.
- **The local judge calibration gap carries forward.** In the separate ReconForge project, a rubric fix was reported to take the DeepSeek judge from kappa 0.74 to 0.90 while the local fine-tuned judge regressed from 0.74 to 0.37; those imported figures are **NOT_VERIFIED-here** — extra rules pushed it off its training distribution. That gap stays open until a judge-specific fine-tune exists. LossBench inherits it.
- **No production deployment data yet.** The replay lab runs on recorded traces from our own harnesses and the control plane's adapters. The 12-month goal — a finance operator or fintech team running the control plane on real workload — is a milestone, not an achievement.
- **Small-n statistics.** Where runs use few seeds or few tasks, the reports say so and pair per-seed deltas with confidence intervals instead of hiding variance behind a single number. (As implemented today: paired task-bootstrap intervals within one suite seed; per-seed deltas are not implemented.)

## What's next, and how to run it

Run it yourself, no account, no cloud:

```sh
make install && make validate
```

That gives you the full benchmark with the theorem tests green. The control-plane path is one command:

```sh
lossbench simulate --trace traces.jsonl --policy policy-v2.yaml --cost-model reconciliation
```

flip a threshold in the policy YAML, and read the counterfactual cost and review load. Treat the default replay review path as perfect-review scenario accounting, not evidence about reviewer performance.

The twelve-week plan named release artifacts, but they are not delivered or live merely because this draft mentions them: the Hugging Face dataset, leaderboard Space, interactive demo, full baseline matrix, arXiv paper, and Switchyard issue remain subject to the explicit statuses and triggers in `docs/PLAN-STATUS.md`. No external publication or adoption is claimed here.

I don't expect anyone to adopt our specific K values. I expect the point that K belongs in the formula to become hard to argue with. Nobody owns the metric yet. That's why we're publishing it.

## Links

- Repository: `https://github.com/caiotheodoro/lossbench`
- Architecture and design docs: `https://github.com/caiotheodoro/lossbench/blob/main/docs/ARCHITECTURE.md`
- Hugging Face dataset: canonical existing id `caiotheodoro/lossbench-finance-v1`; the live revision is stale and must not be cited, and corrected republication remains owner/credential-gated (`packaging/hf/README.md`). Leaderboard Space: not currently published; no live URL is claimed
- Interactive demo Space: not currently published; no live URL is claimed
- arXiv paper: not currently published; no live URL or arXiv identifier is claimed
- Previous post, ReconForge: separate-project provenance; no repository-verified live URL is claimed here
