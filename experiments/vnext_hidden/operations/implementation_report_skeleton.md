# Round-27 lossbench vNext pilot implementation report

**Branch:** `devin/q940-r27-lossbench-vnext-pilot`  
**Base:** `origin/main` at `6a2698258da642e58979d230f1a685f5792017c3`  
**Protocol freeze:** `9c01f0f` / D030  
**Harness freeze:** `c4e0d9f22ac1d171fac76c803283ee282d47b682`  
**Final commit:** `FINAL_COMMIT`

## 1. Outcome

`OUTCOME_LABEL`.

Exact registered reason: `REASON`.

No accuracy claim is made. The run reached `N_EVAL` of 600 first evaluation completions and `N_REPEAT` of 60 repeat completions. Under D030's no-resume rule the partial completions are raw evidence of an incomplete run only; they were not accuracy-scored, and the repeat audit did not begin. This is not evidence that Phi or language models cannot perform hidden-state reconstruction, not H1 evidence, and not external financial validity evidence.

## 2. Mandatory-order compliance

| Required ordering constraint | Evidence |
|---|---|
| Critique defects structurally resolved before hidden-state inference | `docs/VNEXT-HIDDEN-PILOT.md`; D030 in `docs/DECISIONS.md`; commit `9c01f0f` |
| Harness implemented and mock-validated before weights/inference | commit `c4e0d9f`; `tests/test_vnext_hidden_pilot.py` |
| Exact public GGUF pinned and hash-checked | `download_phi.json`; `phi_hf_metadata.json`; SHA-256 `01999f...c0c2` |
| Context, memory and disk preflight before eval generation | `preflight.json` |
| CPU-only local inference, no paid API/GPU/secrets | local loopback llama.cpp artifact logs; zero external cost fields |
| Hard-stop/no-resume outcome preserved | `run_status.json`, `summary.json`, `validation.json` |
| First completions/raw logs preserved | `completions_eval.jsonl`, `completions_health.jsonl`, `phi.cache.jsonl`, `server_calls.jsonl`, server stdout/stderr |
| Replay-only validation/card generation | `validation.json`, `operational_audit.json`, `pilot_card.md`, `pilot_card.json` |
| No PR/merge | branch push only |

## 3. Critique amendment closure

| Critique amendment | Resolution before inference |
|---|---|
| 1. coherent inferential target/randomness | Finite fixed-artifact estimand; McNemar/bootstrap/binomial values explicitly descriptive, never gates (`docs/VNEXT-HIDDEN-PILOT.md` §1). |
| 2. strong-label overclaim / absolute gates | `STRONG_CONSTRUCT_POSITIVE_FIXED_ARM` removed; positive labels require strict JSON ≥540/600, strict correctness ≥375/600, conditional reconstruction ≥0.65 and +57/600 over both comparators (§7). |
| 3. strict serialization versus reasoning | Strict JSON parse, strict contract correctness, conditional reconstruction and component accuracy are separated endpoints (§6). |
| 4. comparator adequacy | No post-floor comparator was added; every positive claim is explicitly bounded to exactly `explicit_lookup` and `naive_latest` (§2, §7). |
| 5. resume loophole | A hard-stop/interruption before all 660 generations is permanently `INCOMPLETE_NO_MODEL_EVIDENCE`; no confirmatory resume exists (§5). |
| 6. cache/configuration binding | Cache keys include weights, exact messages, temperature, max tokens and canonical serving fingerprint; validation recomputes them (§3, `serve.py`). |
| 7. fresh no-cache repeat audit | Repeat requires distinct process/session, no cache arguments, launch after final eval row, fixed ascending positions and miss/off rows (§5, `repeat_hidden.py`, `validate_pilot.py`). |
| 8. preflight command and health prompts | `preflight_pilot.py` and exactly three fixed health prompts were frozen (§4). |
| 9. generation order | Exact order is health A/B/C, then suite positions 0..599; repeat positions fixed ascending after eval only (§4-5). |
| 10. strict JSON/answered semantics | Whole-document JSON only; Markdown/prose/repair, duplicate keys and non-standard constants rejected; `answered` requires string `verdict` (§6, `pilot.py`). |
| 11. full serving environment pin | `llama-cpp-python==0.3.38`, locked sdist hash, Python/OS/CPU/compiler/shared-library/package fingerprint required in `preflight.json` (§3). |
| 12. context feasibility | Feasibility was conditional; tokenizer-only preflight with zero generated tokens had to pass or the exact `INFEASIBLE_CONTEXT` outcome fired (§4). It passed. |
| 13. expanded effort accounting | Download/generation/scoring/validation/disk/memory/health early-abort categories and exact accounting rules were frozen (§11). Residual measurement limitations are disclosed in §9 below. |
| 14. public metadata provenance | Raw Hugging Face metadata wrapper committed as `experiments/vnext_hidden/phi_hf_metadata.json` and summarized in the blinded manifest. |
| 15. negative-feasibility boundaries | The frozen protocol preserves CPU-only, single-arm, single-suite, single-draw, no-external-validity and absence-of-evidence boundaries; final documentation repeats them. |

## 4. Frozen measurement configuration

- Evaluation estimand: finite fixed artifact of exactly 600 synthetic hidden-reconciliation v0 tasks; suite SHA-256 `94d2d903f91dcad2962668218efaaf5ccb56bdbe53e3156fa5ac70c30c2ed8e3`.
- Train suite: seed 7101, 400 tasks, SHA-256 `d55199f36610a2bd741a7270e80d13e24dfec1e9e67001b650b6c4bce9c7aefc`.
- Model: `microsoft_Phi-4-mini-instruct-Q4_K_M.gguf` from `bartowski/microsoft_Phi-4-mini-instruct-GGUF` revision `7ff82c2aaa4dde30121698a973765f39be5288c0`; 2,491,874,688 bytes; SHA-256 verified.
- Engine: `llama-cpp-python` 0.3.38; locked sdist SHA-256 `0570c9736b5e2a239b651da18687238eeba7fc2369dcdfd8cbb009dc1321e23f`.
- Serving: `n_ctx=2048`, seed 0, 4 threads/batch threads, temperature 0.0, max 96 completion tokens, one user message, one step, no retries.
- Serving fingerprint: `5f85957c24827b101506ad92d2da790e2825374add589207cefeb9e858e104cf`.

## 5. Execution chronology

FILL_CHRONOLOGY

## 6. Resource and effort accounting

FILL_EFFORT

## 7. Validation performed

FILL_VALIDATION

## 8. Scientific interpretation boundary

The incomplete outcome is operational evidence about the feasibility of this exact quantized CPU serving configuration under the frozen hard budgets on the shared VM. It is not a negative capability measurement. No strict-parse rate, correctness rate, comparator difference, repeat-stability rate or hidden-state ability claim is inferred from the unscored partial completions. D016 and C18 are unchanged.

## 9. Deviations, limitations and issues

FILL_ISSUES

## 10. Final repository state

FILL_FINAL
