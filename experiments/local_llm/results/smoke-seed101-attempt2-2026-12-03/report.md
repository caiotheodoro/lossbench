# LossBench Report

## Metadata

- cost_model: reconciliation

- generated_at: 2026-12-03T22:45:49.886025+00:00

- suite: finance-v1

## Losses

| Model | Loss |
| --- | --- |
| rule_oracle | 0.0000 |
| phi-4-mini-instruct-q4_k_m | 110.2000 |
| qwen2.5-7b-instruct-q4_k_m | 133.0000 |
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

## Cost Sensitivity: phi-4-mini-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 110.2000 |
| 2.0000 | 200.2000 |
| 5.0000 | 470.2000 |
| 10.0000 | 920.2000 |
| 100.0000 | 9020.2000 |

## Cost Sensitivity: qwen2.5-7b-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 133.0000 |
| 2.0000 | 243.0000 |
| 5.0000 | 573.0000 |
| 10.0000 | 1123.0000 |
| 100.0000 | 11023.0000 |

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
| phi-4-mini-instruct-q4_k_m | 0.3129 | 120 |
| qwen2.5-7b-instruct-q4_k_m | 0.3579 | 120 |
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
| modal_constant | qwen2.5-7b-instruct-q4_k_m | 850.4000 | [544.4000, 1186.8150] | 0.4083 | [0.3000, 0.5083] | models | 0.0056 | yes | 0.0000 |
| modal_constant | phi-4-mini-instruct-q4_k_m | 873.2000 | [568.7800, 1207.6100] | 0.4750 | [0.3667, 0.5833] | models | 0.0056 | yes | 0.0000 |
| blind_enumerator | rule_oracle | 983.4000 | [686.5950, 1309.0050] | 0.7917 | [0.7167, 0.8583] | reference_controls | 0.0024 | yes | 0.0000 |
| blind_enumerator | qwen2.5-7b-instruct-q4_k_m | 850.4000 | [544.4000, 1186.8150] | 0.4083 | [0.3000, 0.5083] | models | 0.0056 | yes | 0.0000 |
| blind_enumerator | phi-4-mini-instruct-q4_k_m | 873.2000 | [568.7800, 1207.6100] | 0.4750 | [0.3667, 0.5833] | models | 0.0056 | yes | 0.0000 |
| rule_oracle | qwen2.5-7b-instruct-q4_k_m | -133.0000 | [-196.6000, -76.7950] | -0.3833 | [-0.4667, -0.3000] | models | 0.0056 | yes | 0.0000 |
| rule_oracle | phi-4-mini-instruct-q4_k_m | -110.2000 | [-168.8000, -59.2000] | -0.3167 | [-0.4000, -0.2333] | models | 0.0056 | yes | 0.0000 |
| qwen2.5-7b-instruct-q4_k_m | phi-4-mini-instruct-q4_k_m | 22.8000 | [-46.0000, 92.0000] | 0.0667 | [-0.0250, 0.1583] | models | 1.0000 | no | 0.1860 |

## Honest Limits

1. synthetic data only; severity costs are contested, sourced inputs

2. single run, one seed; parse failures count as misses, and so do provider failures that survive the retries, a completion with no content among them (per-arm runner_error_rate, parse_rate and no_answer_rate are in the H1 block of intervals.json)

3. floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) are key-free reference points, not models; an interval between two of them shows the instrument can separate arms, it is not evidence for H1

4. intervals resample tasks within one generated suite (one suite seed); they do not cover variation across suite seeds or across model samples

5. the reconciliation prompt does not state every rule its verifier applies (amount tolerance, value-date rule); see docs/CLAIMS.md

6. paired intervals, family `models`: Holm over 28 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0056 against alpha 0.05; 24 separated.

7. paired intervals, family `reference_controls`: Holm over 12 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0024 against alpha 0.05; 8 separated.

8. H1 (model): 2 tests (pairs x reconciliation, principal_risk), Holm-adjusted intersection-union p_flip; supported 0, not observed 1, no verdict 0, ineligible 0.
