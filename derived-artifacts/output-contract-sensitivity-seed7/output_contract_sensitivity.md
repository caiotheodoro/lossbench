# Output-contract sensitivity documentation

Generated deterministically from the companion JSON. This document is legacy parser-sensitivity documentation over stored logical completion text, not a measurement.

## Arm-by-reading aggregate table

| arm | reading | rows | parse/admission | correctness count | correctness rate | correctness label |
|---|---|---:|---:|---:|---:|---|
| phi-4-mini-instruct-q4_k_m | historical_extraction_v2 | 3000 | 3000/3000 | 2067 | 0.689 | historical_extraction_verifier_correct |
| qwen2.5-7b-instruct-q4_k_m | historical_extraction_v2 | 3000 | 3000/3000 | 1940 | 0.6466666666666666 | historical_extraction_verifier_correct |
| phi-4-mini-instruct-q4_k_m | raw_exact_whole_text_json_v1_posthoc | 3000 | 0/0 | 0 | 0.0 | unschema_verifier_correct |
| qwen2.5-7b-instruct-q4_k_m | raw_exact_whole_text_json_v1_posthoc | 3000 | 3000/3000 | 1940 | 0.6466666666666666 | unschema_verifier_correct |
| phi-4-mini-instruct-q4_k_m | oracle_free_contract_v1_posthoc | 3000 | 0/0 | 0 | 0.0 | contract_verifier_correct |
| qwen2.5-7b-instruct-q4_k_m | oracle_free_contract_v1_posthoc | 3000 | 3000/2989 | 1940 | 0.6466666666666666 | contract_verifier_correct |

## H1 gate table

| item | pair | count facts | result/provenance |
|---|---|---|---|
| committed historical H1 | qwen2.5-7b-instruct-q4_k_m/phi-4-mini-instruct-q4_k_m | modal floor pass count 743 | copied historical verdict `not_observed`; no profile has Holm-adjusted p_flip < alpha |
| raw_exact_whole_text_json_v1_posthoc | qwen2.5-7b-instruct-q4_k_m/phi-4-mini-instruct-q4_k_m | phi-4-mini-instruct-q4_k_m: 0, qwen2.5-7b-instruct-q4_k_m: 1940; modal floor pass count 743 | `diagnostic_ineligible_at_modal_floor_no_h1_test`; no H1 test performed |
| oracle_free_contract_v1_posthoc | qwen2.5-7b-instruct-q4_k_m/phi-4-mini-instruct-q4_k_m | phi-4-mini-instruct-q4_k_m: 0, qwen2.5-7b-instruct-q4_k_m: 1940; modal floor pass count 743 | `diagnostic_ineligible_at_modal_floor_no_h1_test`; no H1 test performed |

## Custody and legacy warnings

- Custody unit: `stored logical decoded completion text`.
- Raw-output meaning: `raw exact whole-text JSON admission of stored logical completion text only`.
- Legacy regime: `legacy_understamped_replay`; pass@1 and headline eligibility are false.
- Endpoint response bytes are not available and are not analyzed.

## Mandatory nonclaims

- not robustness, perturbation, paraphrase, adversarial-transform, repetition, hidden-signal, severity-tail, or hidden-state evidence.
- not new inference, a fresh generation, an endpoint measurement, a model rerun, or endpoint-byte custody analysis.
- not raw HTTP response-byte analysis.
- not a new H1 verdict, H1 regrade, H1 rescue, bootstrap, statistical test, or confirmatory measurement.
- not current-regime pass@1 or headline evidence.
- not proof that either model generally can or cannot emit valid JSON.
- not evidence about strong models, model-family ordering, external finance validity, production readiness, human/expert agreement, calibrated USD, or economically useful deployment.
- not prompt-v3 exact-byte admission evidence.
- not a justification for retry, repair, schema recovery, parser replacement, output-admission integration, or robustness-lane substitution.
- not a mutation, weakening, or reinterpretation of frozen evidence.
- lenient extraction never upgrades strict evidence.
- raw strict admission never erases the historical protocol context.
- parser sensitivity never restamps immutable legacy evidence.
