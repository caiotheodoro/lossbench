# Plan status

Status date: 2026-12-10. This page reports delivery against the written plan;
it does not narrow the plan. Evidence paths are relative to this repository.
`spec:Lnnn` references are line numbers in
`docs/superpowers/specs/2026-08-14-regretbench-design.md` at this revision.
Statuses use exactly this controlled vocabulary:

- `delivered`: the promise is implemented and evidenced in the current integrated tree.
- `partial`: some promised surface exists, but a material part is missing.
- `open`: no qualifying delivery exists in the current integrated tree.
- `tested-not-met`: the promise was tested and the evidence did not meet it.

A trigger is the exact event or evidence required to move a row forward. "No
trigger" means the row is delivered for the stated scope; it does not mean the
larger external-impact claim is delivered.

## Success criteria promised by the spec

| Promise | Status | Evidence | Trigger to close / residual |
|---|---|---|---|
| public spec and theorem test (`spec:L855`) | delivered | `docs/superpowers/specs/2026-08-14-regretbench-design.md`; `tests/test_flat_cost_theorem.py` | No trigger for the stated week-2 row |
| reproducible generator (`spec:L856`) | delivered | `src/lossbench/generate/`; `make determinism` | No trigger for finance-v1; a successor suite requires its own governed generator |
| external reader can understand the metric (`spec:L857`) | partial | `README.md`, `docs/ARCHITECTURE.md`, and `docs/paper/lossbench-draft.md` exist | Independent external reader/use evidence; do not fabricate comprehension or adoption |
| benchmark runs locally from a clean checkout (`spec:L861`) | delivered | `make reproduce`; `tests/test_frozen_harness_bytes.py`; Linux/macOS CI matrix in `.github/workflows/ci.yml` | No trigger for the committed artifact path; future artifacts must join the same gate |
| at least five model baselines (`spec:L862`) | open | `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` records two real local model arms, neither one of the spec baseline-matrix rows | A pre-registered roster with at least five eligible models, exact revisions, endpoint/GPU access, prices, smoke evidence, and owner budget approval |
| outcome-verified agent track (`spec:L863`) | delivered | verifier-as-oracle generation/scoring in `src/lossbench/generate/` and `src/lossbench/eval/`; `docs/CLAIMS.md` | No trigger for finance-v1; successor domains need their own verifier evidence |
| cost-sensitivity frontier (`spec:L864`) | delivered | `src/lossbench/metrics/sensitivity.py` implements per-arm error/severity curves and ranking stability; `src/lossbench/run/cli.py` wires actual arm error/severity patterns into metric-v2 reports; `tests/test_sensitivity_curves.py` covers the behavior | No trigger for the implemented metric-v2 report surface; the committed historical artifact remains v1 replay evidence and future measurement claims require their own governed run |
| HF dataset/leaderboard/Space (`spec:L865`) | open | Packaging code exists under `packaging/hf/` and `spaces/`; no current live external artifact is evidenced | Owner publication decision, credentials or trusted publisher, model-output license decision, live revision record |
| LangGraph and `dsh` integration examples (`spec:L866`) | partial | Adapter/bridge code and tests exist: `tests/test_p2_05_langgraph.py`, `tests/test_p2_06_dsh.py` | Runnable examples plus the real JS shim/cordis patch format for `dsh`; no external adoption may be inferred |
| CLI can record and simulate a workload (`spec:L867`) | partial | `lossbench simulate` exists; CLI verbs are `metrics`, `costs`, `decide`, `simulate`, and `version`; ledger recording exists through library/service surfaces in `src/lossbench/ledger/store.py` | Implement a governed `lossbench record` CLI or an explicit maintainer-approved spec amendment; do not claim the nonexistent command exists |
| external model or agent evaluated by another party (`spec:L871`) | open | No independent external execution evidence; the measured boundary is in `docs/CLAIMS.md` | Independent external execution plus a citable artifact; cannot be produced by the owner or agents |
| benchmark cited or integrated by a model/harness project (`spec:L872`) | open | No external citation/integration evidence; the measured boundary is in `docs/CLAIMS.md` | External adoption evidence; cannot be fabricated or self-supplied |
| at least one finance operator or fintech team testing the control plane (`spec:L873`) | open | No operator/practitioner test evidence; production-use limits are in `SECURITY.md` | Real operator use, permissioned evidence, privacy/security review |
| reproducible evidence that loss-aware policy beats cost-only routing at a fixed budget (`spec:L874`) | tested-not-met | `experiments/related_work_h2h/results/h2h_seed7_llm.json` is present and complete; its post hoc routing comparisons record `loss_aware_beats_cost_only: false` for `reconciliation`, `principal_risk`, and `usd_back_office_v1` on the stored seed-7 workload | A future reviewed, protocol-exact governed measurement whose artifact meets the routing criterion, or an explicit maintainer-approved spec amendment; the present artifact is a workload-specific offline comparison, not live routing or external-validity evidence |
| a credible decision between staff/lab adoption and product commercialization (`spec:L876`) | open | No owner decision record in `docs/DECISIONS.md` | Explicit owner/maintainer decision; agents cannot substitute for it |

## Baseline matrix arms promised by the spec

These rows track the individual arms named at `spec:L631`-`spec:L637`. None is
delivered by the committed seed-7 artifact. The measured artifact instead uses
the two D014 local open-weight arms recorded in `docs/CLAIMS.md` H1/C7.

| Promise | Status | Evidence | Trigger to close / residual |
|---|---|---|---|
| ReconForge Qwen3-1.7B LoRA baseline (`spec:L631`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Exact revision/weights, authorized training or reuse path, smoke, registration, budget/compute |
| base Qwen3-1.7B baseline (`spec:L632`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Exact revision, endpoint/runtime, smoke, registration, budget/compute |
| Qwen3.8-27B zero-shot baseline (`spec:L633`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Exact revision, endpoint/GPU access, price/budget approval, smoke, registration |
| Qwen3.8-27B finance adapter baseline (`spec:L634`) | open | No adapter or matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Authorized training data/protocol, GPU budget, exact revision, smoke, registration |
| Nemotron-3.5-Lightning baseline (`spec:L635`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Exact revision, endpoint/GPU access, price/budget approval, smoke, registration |
| DeepSeek V4-Flash baseline (`spec:L636`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Exact revision, endpoint access, price/budget approval, smoke, registration |
| Qwen3.8-2.4T-A95B where economically feasible (`spec:L637`) | open | No matching measured arm in `artifacts/2026-12-05T003713-openai_compat-seed7-steps1/runconfig.json` | Owner economic-feasibility decision, exact revision, endpoint access, price/budget approval, smoke, registration |

## Cross-cutting honesty rows required by the current evidence boundary

| Promise | Status | Evidence | Trigger to close / residual |
|---|---|---|---|
| Finance-v2 registered measurement | open | `docs/DECISIONS.md` records the finance-v2 stoppage/governance boundary; no authorized finance-v2 suite, pre-registration tag, roster, smoke, or measurement artifact exists in the current integrated tree | Deferred finance-v2 generator/manifests; explicit loss-severity freeze; exact roster/prices/budget; train smoke; signed pre-registration tag; endpoint/GPU access; owner approval |
| Human or expert labels | open | `docs/CLAIMS.md` records zero human-label evidence for the model measurements | Written labeling protocol, qualified labelers, consent/compensation decision, frozen audit artifacts |
| Production tenant evidence | open | `SECURITY.md` warns the control plane is not production-ready; no tenant evidence is claimed | Tenant authorization, privacy/redaction review, security controls, frozen measurement protocol |
| External adoption or impact | open | No dependent repo, citation, accepted upstream PR, or independent evaluation evidence; the external-use boundary is in `docs/CLAIMS.md` | External evidence not controlled by the owner; never fabricated |

## Current measured boundary

The seed-7 finance-v1 measurement is real but narrow: two small quantized
local open-weight models, one seed, one generation per task. H1 is
`not_observed` under the frozen stored-severity construct. The USD stakes
artifact is descriptive post hoc evidence, not H1 evidence. The stub artifact
is pipeline smoke output only. The reproduction-gate and USD-stakes changes are
present in this integration. The offline related-work head-to-head artifact is
also present and is the negative routing evidence behind the `tested-not-met`
row above. No engineering-quality measurement artifact is present in the
current tree. No row may claim future, external, or unintegrated evidence.
