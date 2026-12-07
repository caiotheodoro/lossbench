# D034/v1 hidden-state successor outcome

This directory contains the amended D034 fixed-artifact successor harness and its
first governed execution artifact. The outcome is **`INFEASIBLE_ENVIRONMENT`**.
Zero evaluation, repeat, or health generation requests were dispatched, and zero
model completions exist in this artifact. This is exact negative feasibility and
limited pre-inference harness evidence, not a capability or incapacity claim and
not proof of a validated successor-ready measurement harness.

## Binding boundary

The frozen protocol is `../../docs/VNEXT-HIDDEN-PILOT-V1.md`. The governing
freeze commit is `eed3b89f241624923fef23c8dda05c5e62d86a70`; the byte-identical
evidence copy of the external freeze object has SHA-256
`b84b21a5b9f1110a92777f66df6f17472ea0ce8c31b8a73b242aba0b2ddaafc3`.
The freeze object binds the protocol/harness hashes, clean-tree state, and the
passing mock-only harness report. Hash chains and anchors are procedural tamper
evidence, not protection against a motivated operator who controls the machine
before anchoring.

The D030 partial-run quarantine remained binding: no D030 completion text,
correctness outcome, lenient parse, finish reason, output-content diagnostic,
or content-adjacent diagnostic was inspected or used. The artifact's
`d030_quarantine.json` contains only paths, byte counts, and hashes as a
quarantine control.

## What passed before the no-go

- Mock-only harness tests: 8 passed; no model inference; mutation gates passed.
- pinned weights already existed; no download occurred; bytes `2,491,874,688`
  and SHA-256 `01999f17c39cc3074afae5e9c539bc82d45f2dd7faa3917c66cbef76fce8c0c2`
  matched exactly;
- tokenizer-only context audit: 600 rows, prompt-token sum `693,718`, maximum
  prompt `1,416`, maximum prompt+64 total `1,480` against `n_ctx=2048`, zero
  failing rows;
- contract witnesses: `46` and `39` tokens, both below the frozen 56-token
  limit;
- comparator counts recomputed exactly: schema-only `0/600`, modal constant
  `60/600`, explicit lookup `172/600`, naive latest `318/600`, consensus-no-
  amend `300/600`, consensus-amount-only `360/600`, evidence oracle `600/600`;
- reference/audit verifier agreement: 600 of 600 gold derivations;
- opaque generation input regenerated exactly; semantic key and scenario/task-id
  value scans passed;
- comparator scoring cost inside preflight: `0.5178679709788412` wall seconds
  and `0.517863868000001` process CPU seconds, with zero model calls.

## Exact feasibility result

The frozen conservative generation-CPU screen is:

```text
99,039.0225 * 1.10 + 7 * 170.879 + 10.41
= 110,149.48775 CPU-s
```

against the hard generation cap of `100,800` CPU-s. The conservative margin is
therefore `-9,349.48775` CPU-s. The base all-64-token stress projection alone
would leave only `1,760.9775` CPU-s inside the cap, but the registered
heavy-tail/shared-machine screen is the binding gate. Because that gate failed,
preflight wrote `INFEASIBLE_ENVIRONMENT` and generation was never authorized.

Preflight machine state included 8 logical CPUs, 10,851,753,984 disk bytes free,
25,113,264,128 memory bytes available, and 1-minute load average
1.09619140625. Those are point-in-time facts, not part of the conservative
arithmetic.

## Validation and cost

The sealed evidence supermanifest is
`be410e6061f27244475f9e1e9e85065a49bc0b710d8a77b6daf97e7339c59cf5`.
The independent read-only validator passed all 21 checks then implemented,
including freeze-root binding, harness proof, comparator counts, conformance,
blinding/value scans, fallback label, manifest hashes, read-only validation,
and absence of model evidence files. The separately sealed validation bundle is
under `validation/model_pilot_v1_phi4mini/`; its report SHA-256 is
`c9469330c049e20ae45c3fa9316a1ef9d9ace6bd5fda9ec4b958c556b0d1954f`.

That historical pass is narrower than the frozen protocol's complete-harness
requirements. Later adversarial verification found that the validator did not
perform complete independent rescoring, did not prove repeat/session/cache
ordering, did not enforce the artifact expectation matrix or exact cost closure,
and did not record audit agreement over every comparator outcome/conformance
case. It also found a generation-driver CPU defect: eval-server CPU was read
after `wait()` reaped the process, so eval CPU could be omitted during repeat;
aggregate and absolute measurement caps were not enforced across stages. These
defects did not fabricate the fallback because zero generation ran, but they
prevent calling the harness validated or successor-ready. The post hoc repaired
validator in this branch intentionally fails this legacy artifact on the missing
matrix/cost/audit-proof/accounting fields; that negative validation is a
structural review result, not a change to the preserved feasibility outcome.

Measured process cost in the artifacts:

- download: 0 wall/CPU seconds and 0 bytes (hash-valid weights already existed);
- preflight: `15.88130641495809` wall seconds and `15.800866875` CPU seconds;
- generation: 0 wall/CPU seconds, 0 model calls, 0 tokens;
- scoring: 0 because generation was never authorized;
- independent validation: `0.8105952640762553` wall seconds and
  `0.8032038639999999` CPU seconds, recorded in the validation report;
- paid API USD: exactly 0; GPU seconds: exactly 0; human labels: exactly 0.

Final seal invocation cost is not separately represented inside the sealed
evidence because updating that file after sealing would invalidate the seal; it
is therefore not fabricated. This is now treated as a frozen cost-closure defect,
not as exact compliance. The successor prototype adds external post-seal cost
sidecars and a closure artifact whose accounting endpoint is final validation
bundle sealing, so sealed bytes are never mutated. Implementation/operator effort
is qualitative and is reported in the campaign implementation report, not as
elapsed model cost.

## Interpretation

This artifact does not measure Phi, hidden-state reasoning, comparator
separation, calibration, severity-weighted loss, or repeat stability. It does
show that the frozen conservative budgeting screen failed before generation and
that several pre-inference instrument checks were executable without relaxing
that gate. It does not show that the complete generation/scoring/validation
machinery was valid. Post hoc structural repairs in this branch are prototype
successor-harness evidence only and require a new freeze before any measurement.
The three suite seeds remain strata rather than replication;
comparator labels are explicitly non-oracle; the perfect oracle is circular as
validation and dominates accuracy/marginal dollar cost by construction; the
suite remains synthetic, self-oracled, and not externally valid.

## Reproduce validation

```sh
PYTHONPATH=. .venv/bin/python experiments/vnext_hidden_v1/validate_v1.py \
  experiments/vnext_hidden_v1/results/model_pilot_v1_phi4mini \
  --out /tmp/d034-validation-report.json
```

The validator writes only to the external `--out` path. Do not copy its report
back into the sealed evidence directory. With the corrected post hoc validator,
the command is expected to exit nonzero for this legacy artifact because the
artifact lacks the now-required expectation-matrix/evidence-class vocabulary,
recorded comparator/conformance audit proof, summary cost block, and measurement
`t0` accounting. That failure is deliberate fail-closed evidence of the verifier
blockers; it does not alter the original zero-generation feasibility facts.
