# LossBench Report

## Metadata

- cost_model: reconciliation

- generated_at: 2026-12-02T16:49:41.386090+00:00

- suite: finance-v1

## Losses

| Model | Loss |
| --- | --- |
| rule_oracle | 0.0000 |
| qwen2.5-3b-instruct-q4_k_m | 486.8000 |
| qwen2.5-1.5b-instruct-q4_k_m | 753.6000 |
| blind_enumerator | 983.4000 |
| modal_constant | 983.4000 |

## Cost Sensitivity: blind_enumerator

| ratio | loss |
| --- | --- |
| 1.0000 | 983.4000 |
| 2.0000 | 1923.4000 |
| 5.0000 | 4743.4000 |
| 10.0000 | 9443.4000 |
| 100.0000 | 94043.4000 |

## Cost Sensitivity: modal_constant

| ratio | loss |
| --- | --- |
| 1.0000 | 983.4000 |
| 2.0000 | 1923.4000 |
| 5.0000 | 4743.4000 |
| 10.0000 | 9443.4000 |
| 100.0000 | 94043.4000 |

## Cost Sensitivity: qwen2.5-1.5b-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 753.6000 |
| 2.0000 | 1473.6000 |
| 5.0000 | 3633.6000 |
| 10.0000 | 7233.6000 |
| 100.0000 | 72033.6000 |

## Cost Sensitivity: qwen2.5-3b-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 486.8000 |
| 2.0000 | 936.8000 |
| 5.0000 | 2286.8000 |
| 10.0000 | 4536.8000 |
| 100.0000 | 45036.8000 |

## Cost Sensitivity: rule_oracle

| ratio | loss |
| --- | --- |
| 1.0000 | 0.0000 |
| 2.0000 | 0.0000 |
| 5.0000 | 0.0000 |
| 10.0000 | 0.0000 |
| 100.0000 | 0.0000 |

## Calibration

| Model | ECE | n |
| --- | --- | --- |
| blind_enumerator | 0.0350 | 120 |
| modal_constant | 0.0350 | 120 |
| qwen2.5-1.5b-instruct-q4_k_m | 0.6219 | 120 |
| qwen2.5-3b-instruct-q4_k_m | not measured (no stated confidence) | 120 |
| rule_oracle | 0.0000 | 120 |

## Floors and ceiling

| Arm | pass@1 | Loss | ECE |
| --- | --- | --- | --- |
| modal_constant | 0.2083 | 983.4000 | 0.0350 |
| blind_enumerator | 0.2083 | 983.4000 | 0.0350 |
| rule_oracle | 1.0000 | 0.0000 | 0.0000 |

## Paired intervals (reconciliation; task bootstrap, 10000 resamples, Holm-adjusted within family)

| A | B | loss A-B | 95% CI | err-rate A-B | 95% CI | family | p (Holm) | separated | rank-disagreement share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| modal_constant | blind_enumerator | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | reference_controls | 1.0000 | no | 0.0000 |
| modal_constant | rule_oracle | 983.4000 | [686.5950, 1309.0050] | 0.7917 | [0.7167, 0.8583] | reference_controls | 0.0024 | yes | 0.0000 |
| modal_constant | qwen2.5-1.5b-instruct-q4_k_m | 229.8000 | [47.5950, 449.8050] | 0.1250 | [0.0333, 0.2167] | models | 0.0924 | no | 0.0056 |
| modal_constant | qwen2.5-3b-instruct-q4_k_m | 496.6000 | [234.5750, 787.8000] | 0.0500 | [-0.0583, 0.1500] | models | 0.0056 | yes | 0.1680 |
| blind_enumerator | rule_oracle | 983.4000 | [686.5950, 1309.0050] | 0.7917 | [0.7167, 0.8583] | reference_controls | 0.0024 | yes | 0.0000 |
| blind_enumerator | qwen2.5-1.5b-instruct-q4_k_m | 229.8000 | [47.5950, 449.8050] | 0.1250 | [0.0333, 0.2167] | models | 0.0924 | no | 0.0056 |
| blind_enumerator | qwen2.5-3b-instruct-q4_k_m | 496.6000 | [234.5750, 787.8000] | 0.0500 | [-0.0583, 0.1500] | models | 0.0056 | yes | 0.1680 |
| rule_oracle | qwen2.5-1.5b-instruct-q4_k_m | -753.6000 | [-1043.2050, -494.1900] | -0.6667 | [-0.7500, -0.5833] | models | 0.0056 | yes | 0.0000 |
| rule_oracle | qwen2.5-3b-instruct-q4_k_m | -486.8000 | [-700.2000, -302.5950] | -0.7417 | [-0.8083, -0.6750] | models | 0.0056 | yes | 0.0000 |
| qwen2.5-1.5b-instruct-q4_k_m | qwen2.5-3b-instruct-q4_k_m | 266.8000 | [72.8000, 494.6100] | -0.0750 | [-0.1583, 0.0083] | models | 0.0392 | yes | 0.9470 |

## Honest Limits

1. synthetic data only; severity costs are contested, sourced inputs

2. single run, one seed; parse failures count as misses, and so do provider failures that survive the retries, a completion with no content among them (per-arm runner_error_rate, parse_rate and no_answer_rate are in the H1 block of intervals.json)

3. floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) are key-free reference points, not models; an interval between two of them shows the instrument can separate arms, it is not evidence for H1

4. intervals resample tasks within one generated suite (one suite seed); they do not cover variation across suite seeds or across model samples

5. the reconciliation prompt does not state every rule its verifier applies (amount tolerance, value-date rule); see docs/CLAIMS.md

6. paired intervals, family `models`: Holm over 28 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0056 against alpha 0.05; 17 separated.

7. paired intervals, family `reference_controls`: Holm over 12 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0024 against alpha 0.05; 8 separated.

8. H1 (model): 2 tests (pairs x reconciliation, principal_risk), Holm-adjusted intersection-union p_flip; supported 0, not observed 0, no verdict 1, ineligible 0.
