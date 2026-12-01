# Claims and their evidence

One row per claim the README, paper draft or blog makes. Status is one of:

- `measured`: a number produced by code in this repository, with the file that
  holds it or the test that pins it.
- `control only`: shown on a constructed input. It demonstrates that the
  instrument works, not that models behave this way.
- `unmeasured`: no evidence in this repository.

`tests/test_claims.py` fails if a `measured` or `control only` row names an
evidence path that does not exist, or if the H1 row is marked `measured` while
the committed artifact is a stub run.

| ID | Claim | Status | Evidence |
|---|---|---|---|
| H0 | Under a flat cost profile, severity-weighted loss is K x errors, so loss ranking equals accuracy ranking. | measured | `tests/test_flat_cost_theorem.py` |
| H1 | For real models, loss ranking diverges from accuracy ranking as cost asymmetry grows. | unmeasured | none; needs a real-inference run |
| C1 | The instrument detects a loss/accuracy rank flip when one exists, with an interval that excludes zero, and reports none under flat cost or between identical arms. | control only | `tests/test_bootstrap.py` |
| C2 | The scored configuration does not leak the answer key: an input-blind enumerator scores the modal-constant floor at `max_steps=1` and above 0.8 at `max_steps=8`. | measured | `tests/test_benchmark_validity.py`, `artifacts/*/leaderboard.json` |
| C3 | The suite has a chance floor near 0.25 pass@1 and a rule-oracle ceiling of 1.0, reported in every run with paired intervals. | measured | `artifacts/*/leaderboard.json`, `artifacts/*/intervals.json` |
| C4 | Replaying a recorded workload at a lower escalation threshold sends the errors, not the correct cases, to review and lowers loss. | control only | `tests/test_probability_semantics.py` |
| C5 | The contamination certificate covers the suite that was scored, catches verbatim and whitespace-edited copies, and fails on the train seed. | measured | `tests/test_p1_02_contamination.py`, `tests/test_p3_03_finetune_and_run.py`, `artifacts/*/contamination_certificate.json` |
| C6 | Model calibration (ECE) on this benchmark. | unmeasured | none; the stub states no confidence, so ECE is reported as not measured |
| C7 | Model pass rates, losses or rankings on this benchmark. | unmeasured | none; the committed artifact is a gold-keyed stub run |

## Known gaps that bound these claims

- The rule oracle scores 1.0 from the prompt's INPUT block alone, so the suite
  is solvable by a short rule program. A model's score measures whether it
  applies stated and unstated rules, not open-ended judgement.
- The reconciliation prompt does not state every rule its verifier applies
  (amount tolerance, value-date rule). Fixing that changes task signatures and
  the published dataset, so it is left as a maintainer decision.
- Intervals resample tasks inside one suite seed. Across eval seeds 7, 101,
  777 and 2024 the modal floor moved between 0.2367 and 0.2933 (100 tasks per
  domain), which the intervals do not include.
- C1 and C4 use constructed error patterns. They say nothing about how often
  real models err on high-severity tasks.
