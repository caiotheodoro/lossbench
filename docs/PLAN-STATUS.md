# Plan status

Status date: 2026-12-09. This page reports delivery against the written plan;
it does not narrow the plan. Rows marked blocked name the exact trigger that
can close them. Evidence paths are relative to this repository.

| Commitment | Status | Evidence / exact open trigger |
|---|---|---|
| Public spec and theorem test | done | `docs/superpowers/specs/2026-08-14-regretbench-design.md`, `tests/test_flat_cost_theorem.py` |
| Reproducible generator | done for finance-v1 | `src/lossbench/generate/`, `make determinism` |
| External reader can understand the metric | partial | README and paper exist; no external reader study or independent use is claimed |
| Benchmark runs locally from a clean checkout | done for the committed artifact path | `make reproduce`; Linux/macOS support statement in README |
| At least five model baselines | open | Only two real local model arms are measured in the seed-7 artifact. Trigger: a pre-registered roster with at least five eligible models, prices/endpoint access, smoke, and owner budget approval |
| Outcome-verified agent track | done for finance-v1 | verifier-as-oracle generation and outcome scoring; `docs/CLAIMS.md` |
| Cost-sensitivity frontier | done for finance-v1 reports | `src/lossbench/metrics/sensitivity.py`, report output |
| HF dataset, leaderboard, and interactive Space live | open | Packaging exists under `packaging/hf/`; no live external publication is claimed. Trigger: owner publication decision, credentials/trusted publisher, model-output license decision |
| LangGraph integration example | partial | adapter exists; no external adoption or production workload claimed |
| `dsh` integration example | partial | bridge contract exists; real JS shim/cordis patch format remains open |
| CLI record and simulate workload | done for local synthetic/recorded workloads | `lossbench` CLI, replay simulator; no tenant production data |
| External model or agent evaluated by another party | open | Requires independent external execution and citable artifact; must not be fabricated |
| Benchmark cited or integrated by a model/harness project | open | Requires external adoption evidence |
| Finance operator or fintech team testing control plane | open | Requires real operator/practitioner use and permissioned evidence |
| Loss-aware policy beats cost-only routing at fixed budget | open pending related-work head-to-head integration | Trigger: committed `experiments/related_work_h2h/results/h2h_seed7_llm.json` in the integration branch and honest verdict; if tested and not met, this row must say so |
| Staff/lab adoption vs product commercialization decision | open | Owner decision; no agent may substitute for it |
| Finance-v2 registered measurement | blocked | Requires the deferred finance-v2 generator/manifests, explicit loss-severity freeze, exact roster/prices/budget, smoke, signed pre-registration tag, endpoint/GPU access, and owner approval. Do not infer it from finance-v1 |
| Human or expert labels | blocked | Requires a written labeling protocol, qualified labelers, consent/compensation decision, and frozen audit artifacts |
| Production tenant evidence | blocked | Requires tenant authorization, privacy/redaction review, security controls, and a frozen measurement protocol |

## Current measured boundary

The seed-7 finance-v1 measurement is real but narrow: two small quantized
local open-weight models, one seed, one generation per task. H1 is
`not_observed` under the frozen stored-severity construct. The USD stakes
artifact is descriptive post hoc evidence, not H1 evidence. The stub artifact
is pipeline smoke output only.
