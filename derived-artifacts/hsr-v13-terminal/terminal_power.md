# Terminal analytic power/threshold artifact: amended HSR v1.3

**Status: terminal zero-inference analysis; `STOP_UNDERPOWERED_BEFORE_INFERENCE`.**
No model inference, benchmark measurement, generation, network access, paid API, secret,
GPU use, or human labeling is involved.

This artifact implements the terminal path recommended by the round-54 critique. It does
not overwrite HSR-micro, round-45 evidence, D030/D034 evidence, or any frozen artifact.
`docs/HSR-MICRO-V1.md` and the preserved validation bundle remain the evidence boundary:
HSR-micro produced no confirmatory measurement and no capability or incapacity evidence.

## Exact derivation represented in code

The script `scripts/hsr_v13_terminal_power.py` explicitly represents the amended v1.3
counts and rules: 180 evaluation rows, 15 rows in each of 12 families,
absolute oracle assignment (`state[amendment.field] = amendment.value`), exact-triple
correctness, two-of-three witness consensus, at most one faulty witness in ordinary noise,
and `T = max(126, Cmax + 18)`.

- Ten zero/one-valid-amendment families contribute
  150 rows on
  which selecting all valid amendments and selecting only the latest valid amendment are
  the same selection.
- `ordered_amount_chain` contributes 15
  oracle-equivalent rows: the sequence-6 amount payload is the absolute final amount
  `initiation + 45.08`, so last-write-wins oracle application and latest-only application
  leave the same state.
- `mixed_amount_date_chain` contributes 0 oracle-equivalent rows: latest-only applies the
  sequence-6 date amendment and never applies the sequence-3 amount amendment, making the
  exact-triple `final_amount` wrong on every row.

Therefore `consensus_latest_amendment` is oracle-equivalent, and hence correct, on at
least **165/180** rows. Thus:

```text
Cmax >= 165
T = max(126, Cmax + 18) >= max(126, 165 + 18)
  = 183 > 180
```

Positive separation is impossible by at least
**3 rows** even before implementation.
The amended v1.3 design's own rule therefore prohibits inference.

## Charitable power stress check

Even if the ordered-chain equivalence were discarded entirely, the charitable lower count
would be 150 and `T = max(126, 150+18) = 168`. For a homogeneous independent planning
model `X ~ Binomial(180, 0.90)`, exact integer arithmetic gives:

```text
P[X >= 168] = 4020743032641730277212848316594963575843451942798840842878882037002555445204379522536805914170238778886387167568309099843440383758031040214846377596025017094195849627662456816891
            / 50000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000
            = 0.08041486065283460554425696633189927151686903885597681685757764074005110890408759045073611828340477557772774335136618199686880767516062080429692755192050034188391699255324913633782
```

That is about **0.08**, below the design's 0.50 owner-power floor while `T > 150`, so the
frozen rule yields `STOP_UNDERPOWERED_BEFORE_INFERENCE`. For fixed `n` and `p`, tail power
is nonincreasing in `T`; every `T >= 168` is no more powerful.

## Residual implementation-readiness defects

These defects are additional reasons the amended design is not implementation-ready. They
are not needed for the terminal power decision, and this list is not represented as an
exhaustive correctness audit:

- the engineered four-token above-boundary settlement beneficiary conflicts with, or at minimum exposes the undefined status of, the exactly-three-token beneficiary domain rule; those rows cannot be generated as written without a further design decision
- corruption semantics for amount-only amendment payloads are unspecified
- single_witness_decoy perfectly correlates present witness index and mutated field through the same j mod 3 cycle
- noise witness selection is non-uniform: witness index 0 has frequency 18/52 versus 17/52 for the other indices among noise occurrences
- the stated cross-arm prompt-uniqueness requirement conflicts with the design's same-prompt two-interface arm construction

## Nonclaims

- no model capability conclusion follows
- no model incapacity conclusion follows
- no hidden-state reasoning conclusion follows
- no comparator-sufficiency conclusion follows beyond the explicitly represented named rule collision
- no claim is made that the residual defect list is exhaustive or that the design is otherwise correct
- no claim is made about HSR-micro outcomes beyond citation of their preserved no-evidence status
- this artifact is not a measurement, not inference, and not authorization to implement or run HSR v1.3

## Provenance

- amended design: `/home/ubuntu/repos/research-unit-campaign/quality940/round54/lossbench/amended-v13-design.md`
- round-54 critique: `/home/ubuntu/repos/research-unit-campaign/quality940/round54/lossbench/amended-v13-critique.md`
- preserved HSR-micro protocol: `docs/HSR-MICRO-V1.md`
- preserved HSR-micro validation: `experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective/validation_report.json`
