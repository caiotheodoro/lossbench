# Finance-v2 contamination design: pre-registered bounds and disjoint-entity generation

Status: **prefreeze pre-registered design surface, recorded in D054 and corrected pre-integration in D055 (both 2026-12-10).**
This document registers contamination bounds and a generator design for a
future finance-v2 suite *before* that suite is generated, frozen, or measured.
It is not a freeze, not a generator implementation, not a contamination
verdict, and not evidence about any model outcome. No finance-v2 evaluation
rows exist, and none were inspected to write it. The motivating measurements
below are the already-public finance-v1 audit artifacts, which are structural
evidence about finance-v1 only.

## 1. Why this exists

`derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`
measured the shipped finance-v1 train/eval boundary with
`lossbench-input-state-minhash-v1` (5-char shingles, 128 permutations,
coefficient seed 11, threshold 0.8). That committed artifact records:

- 231 of 3,000 eval rows at or above the 0.8 near-duplicate threshold against
  the training split (`near_duplicate_eval_rows`, `near_duplicate_eval_rate`
  0.077);
- a maximum nearest-neighbour similarity of 0.8828125;
- detector-control results showing exact-copy detection but a disclosed
  paraphrase-detection failure — the instrument's boundary, stated in
  `docs/CONTAMINATION.md`.

The structural cause is visible in the generators themselves: finance-v1
entity vocabularies are tiny closed pools shared across every seed (e.g.
`_BICS`, `_BENEFICIARIES`, `_CURRENCIES` in
`src/lossbench/generate/reconciliation.py` — five BICs, five beneficiaries,
four currencies). Train and eval differ only by seed, so finite-pool collision
makes near-duplication inevitable regardless of intent. Rotating seeds cannot
fix that; only the generator design can. Because any finance-v2 measurement is
uninterpretable if train and eval share near-duplicate input cases, the bounds
below are registered **now**, before generation, so they cannot be tuned to a
result.

## 2. Registered contamination bounds for finance-v2

These bounds are the pre-registered acceptance gate a finance-v2 suite must
pass **at suite-build time, before any model run on it**. The audit instrument
is `lossbench-input-state-minhash-v1` unchanged (same shingles, permutations,
coefficient seed, threshold, and document representation), extended to the
finance-v2 splits. Changing the instrument after generation requires a new
dated decision and marks the audit post hoc.

A finance-v2 train/eval split pair is contamination-acceptable only if **all**
of the following hold. Each is a hard fail unless marked otherwise.

| # | Bound | Registered acceptance value |
|---|---|---|
| B1 | Exact input-signature overlap train↔eval | zero |
| B2 | Answer-inclusive signature overlap train↔eval | zero |
| B3 | MinHash near-duplicate eval rate at threshold 0.8 | ≤ 0.01 aggregate **and** ≤ 0.01 in every domain |
| B4 | Maximum eval-row nearest-neighbour similarity | < 0.9 |
| B5 | Entity-vocabulary disjointness by construction (§3.1) | zero shared entity surface forms across the train/eval partition, per domain |
| B6 | Template-family disjointness by construction (§3.2) | zero shared template families across the train/eval partition, per domain |
| B7 | Reference-namespace disjointness by construction (§3.3) | zero shared reference prefixes across the partition |

Instrument-quality requirements (reported, not hidden):

- **I1.** The audit artifact must include clean-probe false-fire measurement
  and numeric-jitter/partial-paraphrase detection controls, raw rates beside
  each other, exactly as in the finance-v1 audit design.
- **I2.** If numeric-jitter detection at the 0.8 threshold falls below 0.9 of
  probes, the audit's verdict category is **INCONCLUSIVE**, not PASS: the
  instrument is then too insensitive for the bound evidence to carry weight.
  An inconclusive instrument may never be silently read as decontamination.
- **I3.** Row-level nearest-neighbour identities are recomputed from pinned
  generator inputs; the committed artifact carries the histogram and counts,
  and a separate row-level nearest-neighbour inspection report (the remaining
  audit unit of record from the round-86 issue audit) is produced at build
  time from the same pinned inputs.

Verdict categories are exactly **PASS / FAIL / INCONCLUSIVE**. A suite that
does not PASS may not be registered for measurement use; a FAIL is published
as a FAIL, never reworded. These bounds constrain the *suite*, not outcomes:
they are evaluated before inference exists, so they can never be outcome-derived.

### 2.1 Why these numbers

- B1/B2 continue the exact-overlap criteria already enforced for generated
  certificates; anything nonzero is copying, not coincidence.
- B3's 0.01 ceiling is roughly an order of magnitude below the measured
  finance-v1 aggregate rate (0.077) and is attainable *only* because §3 makes
  near-duplication structurally difficult rather than seed-dependent. A bound
  near the finance-v1 rate would ratify the failure mode this design exists to
  remove; a bound of exactly zero would confuse residual template shape with
  copying and is not pre-registered.
- B4 catches the single worst row even when rates are low; a row at ≥ 0.9
  nearest-neighbour similarity is a near-copy regardless of aggregates.
- B5–B7 are construction invariants: they are verified from generation
  metadata, not similarity, so they cannot be defeated by instrument
  insensitivity.

## 3. Disjoint-entity generator design

The finance-v2 generator (implementation is future work, not this document)
must satisfy these registered design constraints.

### 3.1 Partitioned entity vocabularies

Each domain's entity vocabularies (bank identifiers, beneficiary and
counterparty legal names, customer/ledger party names, and any narrative
entity mentions) are drawn from pools that are:

1. **materially larger than finance-v1's** — registered minimum: at least 40
   distinct surface forms per entity type per partition per domain, so that
   within-partition diversity does not itself collapse into near-duplication;
2. **partitioned disjointly by construction** into a train partition and an
   eval partition using the exact role-independent keyed comparison in §3.1.1,
   fixed before generation — never a manual or outcome-informed assignment,
   and never a hash whose input includes the output role being assigned;
3. verified at build time: the generator emits per-task entity-membership
   metadata, and the build fails closed if any entity surface form appears in
   both partitions.

Entity *types* stay shared (both partitions need plausible beneficiaries);
entity *instances* never cross.

#### 3.1.1 Role-independent keyed partition construction

The partition construction is a fixed design contract, not implemented in this
document:

1. For each domain and entity type, first fix an even-sized candidate pool of
   at least 80 distinct canonical surface forms. Canonicalization is Unicode
   NFC, case folding, replacement of every whitespace sequence by one ASCII
   space, and stripping of leading and trailing whitespace. Empty canonical
   forms and canonical duplicates are rejected. If the fixed pool has fewer
   than 80 distinct canonical forms or has odd size, the build fails closed.
2. Sort the fixed candidate pool by canonical UTF-8 bytes and form
   consecutive unordered pairs. For each canonical surface form, compute a
   keyed BLAKE2s-256 digest with the fixed public 32-byte ASCII key
   `lossbench-financev2-partition-v1` over the byte concatenation
   `domain || NUL || entity-type || NUL || canonical-surface-form`. The key
   is domain separation, not a secret. The suite role (`train` or `eval`) is
   not an input at any point.
3. Within each unordered pair, compare the two digest bytes exactly. If the
   digests are equal, the build fails closed; otherwise the surface form with
   the lower keyed digest is assigned to train and the surface form with the
   higher keyed digest is assigned to eval. Each pair therefore contributes
   exactly one surface form to each partition. This comparison is symmetric in
   the two surface forms and deterministic, and because neither digest input
   contains the role being assigned, the construction is not circular.
4. The candidate pools, canonicalization, key, byte ordering, pairing rule,
   digest-comparison rule, and train/eval orientation are fixed before
   generation and are part of generation metadata. Changing any of them after
   generation or outcome inspection requires a new dated decision and marks
   the affected construction post hoc.

### 3.2 Held-out template families

Statement/ledger/narrative text templates are versioned into named template
families. For each domain, the fixed set of template families is assigned by
the same role-independent keyed comparison defined in §3.1.1, except that the
hash context is `domain || NUL || template-family || NUL ||
canonical-template-family-identifier`, with identifiers canonicalized under
the §3.1.1 rules; the output role is likewise never an input. The fixed
template-family set must have even size. Within each unordered pair, the
lower-digest family is train-only and the higher-digest family is eval-only,
with equal digests failing closed exactly as in §3.1.1. Eval-split tasks are
generated only from eval-only template families that appear nowhere in train
(and vice versa for train-only families). Family membership is recorded per
task in generation metadata and audited under B6. This is the "held-out
template family" arm: even where entities cannot overlap, surface phrasing
also cannot have been memorized as a train-specific pattern.

### 3.3 Reference and identifier namespaces

Transaction/reference/invoice identifiers carry a partition-specific
namespace prefix (e.g. a train-only prefix alphabet and an eval-only one),
so no reference string or reference *shape* is shared across the boundary.
This is verified as a construction invariant (B7), not by similarity.

### 3.4 What is deliberately not disjoint

Amounts, currencies, value dates, tolerances, and severity mixes are **not**
partitioned: realistic financial distributions must overlap or the eval split
stops measuring the same task. Residual similarity from these shared
distributions is exactly what B3/B4 quantify — the MinHash audit is the
designated residual check for everything the construction invariants do not
cover. The severity/event-class distribution is a measurement-design question
owned by the finance-v2 prefreeze scaffold
(`experiments/finance_v2/build_manifest.py`), not by this document.

### 3.5 Fail-closed generation

Generation of a registered finance-v2 suite must refuse to emit a suite whose
construction metadata violates any of B5–B7, and the suite-build must emit the
contamination audit artifact (extending
`scripts/contamination_minhash_audit.py` or a successor named in a later
decision) **before** the suite is eligible for any freeze or model run. There
is no path in which the audit is produced after outcomes are seen.

## 4. Explicit boundaries of this document

- This is a prefreeze design surface under D054, corrected pre-integration by
  D055. It implements nothing: no generator change, no audit extension, no
  suite, no freeze, no evaluation rows, no contamination verdict for finance-v2.
- It does not re-measure, re-grade, or reinterpret finance-v1. The finance-v1
  audit values cited above are quoted from the committed artifact only as
  motivation.
- It does not measure base-model pretraining contamination and does not claim
  semantic independence; even a PASS means only "this synthetic train/eval
  boundary satisfies the registered bounds under the registered instrument",
  exactly the interpretation boundary `docs/CONTAMINATION.md` already states.
- The remaining audit unit of record — the row-level nearest-neighbour
  inspection report — is build-time work for the finance-v2 implementation
  lane, produced from pinned inputs; it is not produced here.
- Implementation of this design, any deviation from these registered bounds,
  and any instrument change each require a new dated decision entry **before**
  the affected suite is generated or any outcome is inspected. Weakening a
  bound after observing a failure would be post hoc and is not authorized.
