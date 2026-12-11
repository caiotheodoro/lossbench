# Finance-v2 contamination prefreeze registration draft

Date: 2026-12-11
Status: **DRAFT ONLY — NOT REGISTERED, NOT FROZEN, NOT MEASURED**

This is the contamination annex text a future finance-v2 freeze must complete
before freeze. It is not itself a pre-registration, a suite freeze, a smoke
run, a run artifact, a contamination verdict, or measurement-readiness
evidence. No finance-v2 evaluation rows exist and none were inspected while
drafting it. The machine-checkable input artifact is
`experiments/finance_v2/contamination_prefreeze_design.json`; the fail-closed
report interface is `experiments/finance_v2/contamination_prefreeze_gate.py`.

## Draft registration text for a future freeze

> ### Contamination evidence annex — finance-v2
>
> **Registration status:** this annex becomes registered only when the future
> finance-v2 freeze decision and signed pre-registration tag named below exist.
> Until then it is not registered and not measured.
>
> **Suite identity:** `[BLANK — owner/registered input]`
>
> **Registered freeze decision:** `[BLANK — owner/registered input]`
>
> **Signed pre-registration tag:** `[BLANK — owner/registered input]`
>
> **Owner freeze approval:** `[BLANK — owner/registered input]`
>
> **Frozen suite manifest path and SHA-256:** `[BLANK — owner/registered input]`
>
> **Build contamination audit path and SHA-256:** `[BLANK — owner/registered input]`
>
> **Nearest-neighbour report path and SHA-256:** `[BLANK — owner/registered input]`
>
> **Run artifact directory:** `[BLANK — owner/registered input]`
>
> **Run contamination certificate path:** `[BLANK — owner/registered input]`
>
> **Run summary path:** `[BLANK — owner/registered input]`
>
> **Leaderboard path:** `[BLANK — owner/registered input]`
>
> The contamination acceptance inputs are the pinned values in
> `experiments/finance_v2/contamination_prefreeze_design.json`: zero exact
> input-signature overlap; zero answer-inclusive overlap; near-duplicate eval
> rate at most 0.01 aggregate and in every domain under the unchanged
> `lossbench-input-state-minhash-v1` threshold 0.8; maximum eval-row
> nearest-neighbour similarity below 0.9; zero cross-partition entity surface
> forms, template families, and reference prefixes. The verdict taxonomy is
> exactly PASS / FAIL / INCONCLUSIVE, with INCONCLUSIVE mandatory when the
> numeric-jitter instrument control falls below the pinned 0.9 probe rate.
>
> The freeze artifact must hash-bind the frozen suite manifest, the PASSing
> build-time contamination audit, and the row-level nearest-neighbour report.
> The run artifact must hash-bind the same frozen suite identity and must
> include a run contamination certificate naming split sizes, seeds or pinned
> seed lineage, the unchanged MinHash method parameters, exact-overlap counts,
> and the build-audit/report hashes. A missing, malformed, inconsistent, FAIL,
> or INCONCLUSIVE artifact fails closed. It may not be reworded as
> decontamination or measurement readiness.
>
> This annex does not measure base-model pretraining contamination and does
> not claim semantic independence. Even a future PASS means only that the
> synthetic train/eval boundary satisfies the registered bounds under the
> registered instrument.

## Why the bounds exist

The motivating evidence is the committed finance-v1 structural artifact
`derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`.
The machine design artifact extracts its split sizes, near-duplicate count and
rate, maximum nearest-neighbour similarity, false-fire control, and perturbation
controls directly from that artifact. It shows why seed rotation over small
shared finance-v1 entity/template pools is insufficient, while also preserving
the instrument boundary: partial paraphrase controls evade the detector. These
are finance-v1 structural measurements only. They are not finance-v2 evidence
and no outcome rows were used.

## Current gate state

The current expected gate result is
`fail_closed_not_registered_not_measured`. The reproduction gate checks this
exact state with `python experiments/finance_v2/contamination_prefreeze_gate.py
--expect-fail-closed`; the design artifact itself is byte-checked with `python
experiments/finance_v2/contamination_prefreeze_design.py --check`. Passing the
contamination evidence interface in the future would satisfy only this one
linkage precondition. It would not close the separate roster, pricing, smoke,
power, endpoint, budget, seed, protocol, or owner-approval blockers for a
finance-v2 measurement.

## Explicit non-authorizations

This draft authorizes none of the following: finance-v2 suite registration,
freeze, smoke on registered seeds, inference, outcome inspection, measurement,
publication, tagging, upload, cost numerics, or weakening any contamination
bound. Any change to the bounds, instrument, construction rule, or evidence
interface requires a new dated decision before affected generation or outcome
inspection.
