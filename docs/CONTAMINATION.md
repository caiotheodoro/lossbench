# Contamination measurement

LossBench has two different contamination instruments. They are not interchangeable.

## Exact and input signatures

`src/lossbench/contamination/monitor.py` defines exact task, answer-inclusive,
gold-independent input, and digit-masked template signatures. Exact overlap and
answer-inclusive overlap are certificate failure conditions for newly generated
run certificates. Input overlap is reported explicitly because it can reveal a
copied input even when the answer key was altered or absent. The digit-masked
template-twin rate is descriptive only: the generators share templates by design.

`derived-artifacts/contamination-input-only-seed7/contamination_input_only.json`
is the byte-reproducible exact input-signature audit. It also contains altered-
and absent-gold controls. Zero exact input overlap in that artifact is not
semantic decontamination. Its immutable JSON array is named `negative_controls`
for schema compatibility, but the `verbatim_answer_present` row must be read as
an exact-copy positive control: it checks that the instrument fires when input
and answer are copied unchanged and is not evidence of robustness. The
altered-gold rows are negative controls for exact/answer-inclusive detection
and positive controls for input-state detection.

Its split sizes are part of its provenance: the exact input-only artifact uses
the run/floor training split of 200 tasks per domain (600 total) against the
scored eval split of 1,000 tasks per domain (3,000 total). It is not an audit of
the larger 500-per-domain train payload shipped by the dataset publisher. That
publication payload is separately certificate-checked, and the MinHash artifact
below is the committed full-shipped-split near-duplicate audit.

## MinHash near-duplicate audit

`src/lossbench/contamination/minhash.py` implements
`lossbench-input-state-minhash-v1` in the Python standard library:

- 5-character shingles;
- 128 independent universal-hash permutations;
- coefficient seed 11;
- near-duplicate threshold 0.8;
- document representation: canonical sorted compact JSON of `domain` plus
  whitespace-normalised `initial_state`.

The representation deliberately excludes prompt text, `gold`, ids, seeds,
signatures, severity and difficulty. Finance-v1 prompts repeat a long invariant
instruction block, so including prompt text would make unrelated same-domain
tasks look artificially similar. Excluding `gold` is necessary to detect input
copies whose answer key was altered or omitted. This is deliberately not the
same payload as the exact `task_signature`; the exact signature asks whether
the whole task surface is identical, while the MinHash audit asks whether the
input case is nearly duplicated.

The committed finite-split audit is
`derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`.
It is regenerated locally with zero inference and zero network access:

```sh
uv run python scripts/contamination_minhash_audit.py
uv run python scripts/contamination_minhash_audit.py --check
```

The artifact records train/eval seeds, per-domain split sizes, ordered-row and
row-set input hashes, the near-duplicate count and rate, the nearest-neighbour
similarity histogram, implementation hashes, and probe controls. Row-level
nearest-neighbour identities are intentionally not committed; they are
recomputed from the pinned generator inputs and code.

## Certificate generations and historical provenance

The tree contains more than one certificate generation. They must be read under
the schema in force when each was written.

- `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/contamination_certificate.json`
  is immutable pre-D053 historical evidence. It records the run's train/eval
  seeds and totals plus exact, answer-inclusive, and template-twin overlap
  values, but it does not contain per-domain sizes, a method object, input-only
  overlap, MinHash parameters, or a MinHash summary. Those fields are not
  backfilled into frozen bytes. The byte hash is bound in
  `derived-artifacts/contamination-input-only-seed7/contamination_input_only.json`,
  which is explicitly labelled as a post hoc structural audit and preserves the
  historical meanings of `content_overlap` and `clean`.
- Newly generated run certificates name the evaluated seed and task count,
  per-domain split sizes, exact-signature and MinHash methods, MinHash
  parameters, input overlap, and a summary MinHash histogram for the suite that
  run actually scored. They are the only certificates interpreted under the
  newer schema.
- The dataset-publication payload certificate is generated for the exact train
  and eval rows being published. It is publication evidence for those rows, not
  a rewrite of either historical run certificate. Its refusal/`valid` surface
  is the publisher's exact-overlap rule as written in `src/lossbench/publish/hf.py`;
  answer-inclusive, input-only, and MinHash values are reported beside it rather
  than retroactively redefined.

Signature names are capability boundaries. The exact task signature is an
exact-surface check. The answer-inclusive and input signatures collapse string
whitespace in their declared structural payloads; they are exact/whitespace
input-state detection surfaces, not semantic paraphrase detectors. MinHash is a
bounded input-state near-neighbour measurement whose own controls show that the
tested partial-paraphrase family evades it. None of these instruments is
semantic decontamination.

## Probe controls

A detector quality claim must name its probe set. The committed audit uses
synthetic control tasks with long variable input-state narratives:

- clean independently generated probes measure false fire;
- exact input copies are a positive control, not evidence of robustness by themselves;
- numeric-jitter copies measure detection under small deterministic numeric edits;
- partial-paraphrase and combined perturbations measure the detector's boundary.

Detection rates in the artifact are raw monitor rates beside the false-fire
rate, never netted or silently reinterpreted. The retired `false_fire` key in
`monitor_report` was not such a measurement; it was an inverted alias of
`clean` and is absent from new reports under D053.

## Interpretation boundary

The audit bounds only the generated train/eval boundary of this dataset. High
input similarity can arise from shared schema, templates, and finite random
entity spaces; it is not by itself proof that a row was copied. Conversely, a
low near-duplicate count would not prove semantic independence, would not
measure base-model pretraining contamination, and would not detect every
paraphrase. The committed artifact's own control section is part of the result.
