# Red-team dispositions by claim

Date: 2026-12-09. This page is keyed by the immutable claim ids in
`docs/CLAIMS.md`; it is not a decorative list of generic attacks. Each row has
one attack, one dated disposition, and the exact check or artifact evidence
used for that disposition. These checks are complements to the full suite, not replacements for it.
The pytest checks named below are the exact focused evidence commands for
their rows. On 2026-12-09 the post-#58 documentation integration ran one pytest matrix over the
test files then named in the rows above; it collected 348 tests and exited 0. The
post-integration documentation/frozen-gate matrix listed below also exited 0. The later
H2H integration adds its own focused row evidence rather than claiming that matrix covered
the H2H surface.

Disposition vocabulary is fixed:

- `withstood`: the attack did not falsify the claim as narrowly written.
- `narrowed`: the claim/evidence boundary had to be narrowed, or the row is
  only valid inside an already narrow boundary.
- `residual`: a known material residual remains even though the narrow gate passes.
- `not_verified`: the asserted evidence is not verified in this repository.
- `falsified`: the attack falsified the claim; the claim must be retracted or rewritten.

No row is currently `falsified`. Imported blog numbers that are not claims in
`docs/CLAIMS.md` are labelled `NOT_VERIFIED-here` at their point of use rather
than being laundered through this table.

| Claim ID | Attack | Date | Disposition | Exact check / evidence and result |
|---|---|---|---|---|
| H0 | Treat flat-cost equivalence as algebra only, with no executable witness | 2026-12-09 | withstood | `uv run pytest -q tests/test_flat_cost_theorem.py`; passed in the focused correction validation |
| H1 | Read the opening or claim as if the pre-registered hypothesis were supported | 2026-12-09 | narrowed | `uv run pytest -q tests/test_claims.py tests/test_h1_validity.py`; H1 remains `not_observed` in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/h1_validity.json`; README opening is hypothesis/status wording |
| C1 | Assume the instrument cannot detect any rank flip because H1 was not observed | 2026-12-09 | withstood | `uv run pytest -q tests/test_bootstrap.py`; constructed positive control passes and remains `control only` |
| C2 | Retry the blind arm and see whether verifier feedback leaks the answer key | 2026-12-09 | narrowed | `uv run pytest -q tests/test_benchmark_validity.py`; leak is demonstrated, so pass@1/H1 uses single-shot only and retry runs are labelled retry-assisted |
| C3 | Publish model numbers without floor/ceiling context | 2026-12-09 | withstood | `uv run pytest -q tests/test_readme_numbers.py`; generated README table includes oracle, lookup, and modal floor values from the validity annex |
| C4 | Replay a lower threshold and claim loss reduction without checking which cases are reviewed | 2026-12-09 | withstood | `uv run pytest -q tests/test_probability_semantics.py`; constructed replay semantics pass and remain `control only` |
| C5 | Assume contamination certificates transfer across train/eval seeds or prompt versions, or miss copied inputs when gold is altered or absent | 2026-12-10 | narrowed | `uv run pytest -q tests/test_p1_02_contamination.py tests/test_p3_03_finetune_and_run.py tests/test_contamination_input_only_audit.py`; certificate/input-only audit gates pass, while historical certificate meanings and prompt-version boundaries remain explicit |
| C6 | Treat ECE as accuracy, or hide which run and confidence semantics produced it (#13 calibration/provenance concern) | 2026-12-09 | residual | `uv run pytest -q tests/test_metrics.py tests/test_local_smoke_evidence.py tests/test_metric_ece_provenance.py`; metric-v2 provenance/type semantics are merged, but the committed seed-7 artifact remains v1 replay evidence and its ECE values do not become externally validated calibration evidence |
| C7 | Treat pass/loss ranks as stable across seeds, severity constructs, stronger models, or false-success scope (#12 outcome-scope concern) | 2026-12-09 | narrowed | `uv run pytest -q tests/test_check_artifact.py tests/test_severity_construct.py`; exact seed-7 replay passes, while C21/severity evidence bounds construct fragility |
| C8 | Use the trained input-reading control as model evidence | 2026-12-09 | withstood | `uv run pytest -q tests/test_h1_control.py`; control artifact banner and CLAIMS keep it `control only` |
| C9 | Read a zero-observed null tail as a proof of the five-percent false-positive bound | 2026-12-09 | narrowed | `uv run pytest -q tests/test_h1_rule.py`; simulation passes, but CLAIMS keeps the zero-observed-tail limitation explicit |
| C10 | Let engine, replay, and threshold fit silently diverge on missing or uncalibrated probability | 2026-12-09 | withstood | `uv run pytest -q tests/test_escalation_predicate.py tests/test_p_error_consumers.py`; shared-semantics gates pass |
| C11 | Hide that a parameter-free lookup defeats both measured models | 2026-12-09 | narrowed | `uv run pytest -q tests/test_cheap_lookup_comparator.py`; lookup evidence passes and remains a post hoc comparator, not a D005 reference arm |
| C12 | Let an unknown severity silently become a low-risk AUTO decision | 2026-12-09 | withstood | `uv run pytest -q tests/test_engine_fail_closed.py`; fail-closed severity behavior passes |
| C13 | Mutate an artifact, manifest, annex, or frozen harness byte and see whether replay still passes | 2026-12-09 | withstood | `uv run pytest -q tests/test_artifact_gate_coverage.py tests/test_real_artifact_manifest.py tests/test_frozen_harness_bytes.py`; mutation gates pass; gitignored binary ledger remains explicitly outside committed coverage |
| C14 | Treat post hoc power simulation as model evidence or as proof H1 would have been detected | 2026-12-09 | narrowed | `uv run pytest -q tests/test_h1_power.py`; power arithmetic passes and CLAIMS keeps it post hoc control-only simulation |
| C15 | Treat the first smoke run as repeatable model capability evidence (#6 endpoint/reproducibility concern) | 2026-12-09 | narrowed | `uv run pytest -q tests/test_local_smoke_evidence.py`; stored smoke rows replay as evidence, while D013 non-repeatability and train-seed boundary remain explicit |
| C16 | Treat the prompt-v2 smoke as seed-7 evidence or hide failed smoke gates | 2026-12-09 | narrowed | `uv run pytest -q tests/test_local_smoke_evidence.py`; failed gates, parse rates, and non-repeatability remain explicit |
| C17 | Treat the passing second-attempt smoke as the registered measurement | 2026-12-09 | narrowed | `uv run pytest -q tests/test_local_smoke_evidence.py`; smoke is train-seed gate evidence only, not H1 evidence |
| C18 | Treat synthetic self-oracled hidden-state floors as external or H1 evidence | 2026-12-09 | narrowed | `uv run pytest -q tests/test_vnext_hidden_state.py`; floor gates pass, while self-oracle/synthetic boundaries remain explicit |
| C19 | Convert an incomplete CPU-stopped pilot into model incapacity or capability evidence | 2026-12-09 | narrowed | `uv run pytest -q tests/test_vnext_hidden_pilot.py`; outcome remains `INCOMPLETE_NO_MODEL_EVIDENCE`, with the cap-crossing row accounted for and excluded from scored completions |
| C20 | Convert pre-inference feasibility fallback into a validated successor harness or incapacity result | 2026-12-09 | narrowed | `uv run pytest -q tests/test_vnext_hidden_pilot_v1.py`; outcome remains `INFEASIBLE_ENVIRONMENT` and harness gaps remain explicit |
| C21 | Use the exposure-aligned sensitivity as a corrected severity assignment or new H1 verdict | 2026-12-09 | narrowed | `uv run pytest -q tests/test_severity_construct.py`; sensitivity reproduces as construct-fragility evidence only |
| C22 | Treat terminal HSR arithmetic as a measurement of hidden-state capability | 2026-12-09 | narrowed | `uv run pytest -q tests/test_hsr_v13_terminal_power.py`; zero-inference terminal arithmetic reproduces and does not overwrite prior frozen evidence |
| C23 | Read post hoc USD stakes as confirmatory H1 evidence or as a universal production saving | 2026-12-09 | narrowed | `uv run pytest -q tests/test_stakes_usd.py tests/test_usd_profile.py`; artifact reproduces byte-exactly and remains descriptive post hoc evidence outside the H1 rule |
| C24 | Treat one stored-workload head-to-head as broad superiority, live routing evidence, or external validity | 2026-12-09 | narrowed | `uv run pytest -q tests/test_related_work_h2h.py`; W1 artifact reproduction remains limited to stored seed-7 completions, with mixed/negative routing cells explicit |
| C25 | Treat the trained-classifier control surface as language-model evidence or a complete registered W2 head-to-head | 2026-12-09 | residual | `uv run pytest -q tests/test_related_work_h2h.py`; W2 remains control-only and incomplete because no W2 routing surface is run or claimed |

Additional post-integration checks run on 2026-12-09:

- `uv run python scripts/decisions_index.py --check` — reproduced, exit 0.
- `uv run pytest -q tests/test_decisions_index.py tests/test_red_team.py tests/test_plan_status.py tests/test_claims.py tests/test_readme_numbers.py tests/test_frozen_harness_bytes.py tests/test_usd_profile.py tests/test_stakes_usd.py` — 44 passed, exit 0.
- `uv run python scripts/check_readme_numbers.py` — README numeric literals artifact-bound or declared, exit 0.
- `make lint` — Ruff passed, exit 0.
- `make reproduce` — artifact replay, README table/figure, and USD-stakes checks reproduced, exit 0.

A future failure requires narrowing or retracting the corresponding claim, or
fixing the defect, before the branch is presented as validated.
