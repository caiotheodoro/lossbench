# vNext hidden-state v0 floor measurement

This directory contains the bounded construct-validity extension registered in
`docs/VNEXT-HIDDEN-STATE.md` and D017. It is **not** part of the frozen D005
suite, not an H1 measurement, and not evidence about any language model.

## What is measured

`results/floor_measurement_v0.json` is the committed control-only measurement.
It was produced after D017 and before any model inference on this extension.
The fixed evaluation set is 600 synthetic tasks: seeds 7001, 7002 and 7003,
200 tasks per seed. Train-only control fitting uses seed 7101, 400 tasks.

Headline control results from that artifact:

| Control | Passes / 600 | Pass rate | Meaning |
|---|---:|---:|---|
| `schema_only` | 0 | 0.0000 | input-blind first-schema answer |
| `modal_constant` | 60 | 0.1000 | constant answer fitted on train only |
| `explicit_lookup` | 172 | 0.2867 | explicit-label search plus shallow surface-copy fallback |
| `naive_latest` | 318 | 0.5300 | applies latest amendments without witness consensus |
| `evidence_oracle` | 600 | 1.0000 | published consensus/reconstruction rules |

All four registered gates pass in the artifact: no explicit answer keys in
input states, zero train/evaluation exact state or prompt overlap, oracle at
least 0.98, every trivial control below 0.45 with exact upper 95% binomial
bound below 0.50, and oracle minus `naive_latest` at least 0.10. The exact
upper bound for the strongest trivial control (`explicit_lookup`) is
0.3186065030.

The power block is a planning calculation for the first future model pilot,
not data. At n=600 against the measured 0.2867 floor, the exact McNemar
enumeration under the registered independent-Bernoulli planning assumption
finds minimum model pass rates of 0.364 for power 0.80 and 0.377 for power
0.90 on the registered 0.001 grid. D019 adds a post-hoc but pre-model
secondary reading against the stronger `naive_latest` comparator (0.5300):
the corresponding minima are 0.612 and 0.625. The artifact states the
independence assumption next to every number. It does not claim independence
holds in a future run, and beating only the explicit lookup floor is not
enough for a strong hidden-state reconstruction claim.

The observed cost of the committed measurement is in the artifact: 0 model
calls, 0 model tokens, 0 GPU-seconds, 0 USD, 0 human labels, and measured
process CPU/wall time. The local-model figures under
`future_local_model_cost_estimate` are estimates only: they scale hidden
prompt whitespace units by seed-7 server rates and are not used in any gate.

## Reproduce

```sh
uv run python experiments/vnext_hidden/measure_floors.py \
  --out /tmp/floor_measurement_v0.json
uv run pytest -q tests/test_vnext_hidden_state.py
```

The scientific control rates, integrity counts, hashes, gates and power
values are pinned by tests. Wall/CPU seconds and the git revision are runtime
provenance and are not expected to be byte-identical.

## D030 Phi pilot outcome

The first model pilot under `docs/VNEXT-HIDDEN-PILOT.md` is committed in
`results/model_pilot_v0_phi4mini/`. Its registered outcome is
`INCOMPLETE_NO_MODEL_EVIDENCE`. The exact driver reason is: `generation CPU budget exhausted`.

Operational facts from the artifacts: the pinned GGUF SHA-256 matched;
tokenizer-only preflight passed with maximum prompt plus completion budget
1,512 tokens against `n_ctx=2048`; the three fixed health calls used
145.9261 wall seconds and 207.0800 CPU seconds; 402 ordered first
mirrored evaluation completion rows exist. Exactly 403 raw eval responses for
positions 0..402 exist in server/cache logs when the terminal cap-crossing row is
counted; position 402 is deliberately not mirrored into completion evidence. The
402 mirrored rows' in-call wall/CPU sums are 11385.5208 and
41127.2600 seconds; driver elapsed generation wall was 11564.676925 seconds and
observed server generation CPU including health was 41457.7900 seconds.
The nominal CPU cap was 41,400 seconds. Because the frozen driver checked that
cap only after an indivisible response returned, the terminal response for
suite position 402 completed in the server/cache logs, adding 123.4500 CPU
seconds and leaving the total 57.7900 seconds over the cap. The driver then
stopped before appending that row to `completions_eval.jsonl`; it was never
scored, rescued or used as evidence. The corrected supplementary operational audit is terminal-row aware: artifact
integrity passes while protocol exactness fails on the CPU cap itself
(`server_rows=406`, health plus mirrored eval completion rows `405`, plus exactly
one classified terminal position-402 server/cache row). That failure is preserved
in `operational_audit.json`; the registered replay validator also fails closed on
the same CPU-cap deviation. The repeat audit never started, no accuracy scorer
ran, and no positive or negative capability claim is made.

The partial completions, first-response cache, server logs, launch manifests,
preflight/environment fingerprint, replay validation and generated card are
preserved in that directory. They are raw evidence of an incomplete run, not a
measurement of hidden-state reasoning ability. D030's no-resume rule means the
missing generations cannot be completed later as confirmatory evidence; any
future attempt requires a new frozen protocol.

D033 corrective provenance is explicit about two pieces of evidence that cannot
be recreated honestly: the original downloader did not directly measure free
disk before download, and no timestamped pre-inference mock-test log was
committed. `predownload_disk_provenance.json` and
`preinference_mock_test_provenance.json` record those absences without
fabricating historical values; the current mock-test log is labelled
post-inference because weights already existed when it ran. Successor code now
writes both artifacts prospectively. D033 also repairs latent scorer/validator
defects for any successor harness (`EXPLICIT_LOOKUP_SEPARATION_ONLY`,
eval-complete/repeat-incomplete validation, the third `FORMAT_LIMITED` trigger
and the planning-only power table). Those repairs are post hoc for D030 and do
not create or rescue a measurement.

## Bound on interpretation

This is a synthetic verifier-as-oracle instrument. The oracle is perfect
because it is the published rule implementation applied to evidence the
generator was designed to make sufficient; that is a ceiling/consistency
check, not independent label validity. There are no human labels and no
external financial records. The output contract requires reconstruction
fields as well as a verdict, so these pass rates are not numerically
comparable with the canonical seed-7 suite. What the measurement does show
is narrower and useful: unlike the canonical suite's explicit signal-to-label
surface, this extension's strongest cheap lookup stays at 0.2867 while
noise-blind latest-write reading loses at least 47 points to the oracle.

The exact binomial upper bounds treat the fixed generated tasks as independent
draws from this generator. They do not include suite-seed selection variance,
semantic clustering of template variants, human-label uncertainty or external
distribution shift. Likewise, the McNemar power numbers are exact only under
the stated independent-correctness planning model. These are design inputs
for a first pilot, not uncertainty intervals for a model result.

D016's negative seed-7 H1 result is unchanged: measured on the two D014
local models, H1 was `not_observed`, and both models were below the canonical
cheap lookup comparator. This v0 extension exists to make that defeat more
interpretable, not to hide or reverse it.
