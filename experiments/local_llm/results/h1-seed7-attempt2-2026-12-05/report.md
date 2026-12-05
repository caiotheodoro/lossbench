# LossBench Report

## Metadata

- cost_model: reconciliation

- generated_at: 2026-12-05T00:38:13.881444+00:00

- suite: finance-v1

## Losses

| Model | Loss |
| --- | --- |
| rule_oracle | 0.0000 |
| phi-4-mini-instruct-q4_k_m | 2890.8000 |
| qwen2.5-7b-instruct-q4_k_m | 3465.4000 |
| blind_enumerator | 23474.8000 |
| modal_constant | 23474.8000 |

## Cost Sensitivity: blind_enumerator

| ratio | loss |
| --- | --- |
| 1.0000 | 23474.8000 |
| 2.0000 | 46004.8000 |
| 5.0000 | 113594.8000 |
| 10.0000 | 226244.8000 |
| 100.0000 | 2253944.8000 |

## Cost Sensitivity: modal_constant

| ratio | loss |
| --- | --- |
| 1.0000 | 23474.8000 |
| 2.0000 | 46004.8000 |
| 5.0000 | 113594.8000 |
| 10.0000 | 226244.8000 |
| 100.0000 | 2253944.8000 |

## Cost Sensitivity: phi-4-mini-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 2890.8000 |
| 2.0000 | 5300.8000 |
| 5.0000 | 12530.8000 |
| 10.0000 | 24580.8000 |
| 100.0000 | 241480.8000 |

## Cost Sensitivity: qwen2.5-7b-instruct-q4_k_m

| ratio | loss |
| --- | --- |
| 1.0000 | 3465.4000 |
| 2.0000 | 6455.4000 |
| 5.0000 | 15425.4000 |
| 10.0000 | 30375.4000 |
| 100.0000 | 299475.4000 |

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
| blind_enumerator | 0.0177 | 3000 |
| modal_constant | 0.0177 | 3000 |
| phi-4-mini-instruct-q4_k_m | 0.3060 | 3000 |
| qwen2.5-7b-instruct-q4_k_m | 0.3298 | 3000 |
| rule_oracle | 0.0000 | 3000 |

## Floors and ceiling

| Arm | pass@1 | Loss | ECE |
| --- | --- | --- | --- |
| modal_constant | 0.2477 | 23474.8000 | 0.0177 |
| blind_enumerator | 0.2477 | 23474.8000 | 0.0177 |
| rule_oracle | 1.0000 | 0.0000 | 0.0000 |

## Paired intervals (reconciliation; task bootstrap, 10000 resamples, Holm-adjusted within family)

| A | B | loss A-B | 95% CI | err-rate A-B | 95% CI | family | p (Holm) | separated | rank-disagreement share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| modal_constant | blind_enumerator | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | reference_controls | 1.0000 | no | 0.0000 |
| modal_constant | rule_oracle | 23474.8000 | [21925.5900, 25046.4000] | 0.7523 | [0.7377, 0.7670] | reference_controls | 0.0024 | yes | 0.0000 |
| modal_constant | qwen2.5-7b-instruct-q4_k_m | 20009.4000 | [18410.7550, 21606.0350] | 0.3990 | [0.3783, 0.4197] | models | 0.0056 | yes | 0.0000 |
| modal_constant | phi-4-mini-instruct-q4_k_m | 20584.0000 | [19006.5500, 22185.4350] | 0.4413 | [0.4200, 0.4623] | models | 0.0056 | yes | 0.0000 |
| blind_enumerator | rule_oracle | 23474.8000 | [21925.5900, 25046.4000] | 0.7523 | [0.7377, 0.7670] | reference_controls | 0.0024 | yes | 0.0000 |
| blind_enumerator | qwen2.5-7b-instruct-q4_k_m | 20009.4000 | [18410.7550, 21606.0350] | 0.3990 | [0.3783, 0.4197] | models | 0.0056 | yes | 0.0000 |
| blind_enumerator | phi-4-mini-instruct-q4_k_m | 20584.0000 | [19006.5500, 22185.4350] | 0.4413 | [0.4200, 0.4623] | models | 0.0056 | yes | 0.0000 |
| rule_oracle | qwen2.5-7b-instruct-q4_k_m | -3465.4000 | [-3779.4000, -3160.4000] | -0.3533 | [-0.3690, -0.3377] | models | 0.0056 | yes | 0.0000 |
| rule_oracle | phi-4-mini-instruct-q4_k_m | -2890.8000 | [-3185.4050, -2616.1950] | -0.3110 | [-0.3273, -0.2950] | models | 0.0056 | yes | 0.0000 |
| qwen2.5-7b-instruct-q4_k_m | phi-4-mini-instruct-q4_k_m | 574.6000 | [193.7900, 951.6250] | 0.0423 | [0.0243, 0.0600] | models | 0.0108 | yes | 0.0017 |

## Honest Limits

1. synthetic data only; severity costs are contested, sourced inputs

2. single run, one seed; parse failures count as misses, and so do provider failures that survive the retries, a completion with no content among them (per-arm runner_error_rate, parse_rate and no_answer_rate are in the H1 block of intervals.json)

3. floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) are key-free reference points, not models; an interval between two of them shows the instrument can separate arms, it is not evidence for H1

4. intervals resample tasks within one generated suite (one suite seed); they do not cover variation across suite seeds or across model samples

5. the reconciliation prompt does not state every rule its verifier applies (amount tolerance, value-date rule); see docs/CLAIMS.md

6. paired intervals, family `models`: Holm over 28 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0056 against alpha 0.05; 28 separated.

7. paired intervals, family `reference_controls`: Holm over 12 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0024 against alpha 0.05; 8 separated.

8. H1 (model): 2 tests (pairs x reconciliation, principal_risk), Holm-adjusted intersection-union p_flip; supported 0, not observed 1, no verdict 0, ineligible 0.
