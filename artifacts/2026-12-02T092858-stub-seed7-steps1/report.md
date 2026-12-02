# LossBench Report

## Metadata

- cost_model: reconciliation

- generated_at: 2026-12-02T09:29:16.772902+00:00

- suite: finance-v1

## Losses

| Model | Loss |
| --- | --- |
| deepseek-v4-flash | 0.0000 |
| nemotron-3.5-lightning | 0.0000 |
| qwen3.8-27b | 0.0000 |
| reconforge-1.7b | 0.0000 |
| rule_oracle | 0.0000 |
| blind_enumerator | 7728.0000 |
| modal_constant | 7728.0000 |

## Cost Sensitivity: blind_enumerator

| ratio | loss |
| --- | --- |
| 1.0000 | 7728.0000 |
| 2.0000 | 15168.0000 |
| 5.0000 | 37488.0000 |
| 10.0000 | 74688.0000 |
| 100.0000 | 744288.0000 |

## Cost Sensitivity: deepseek-v4-flash

| ratio | loss |
| --- | --- |
| 1.0000 | 0.0000 |
| 2.0000 | 0.0000 |
| 5.0000 | 0.0000 |
| 10.0000 | 0.0000 |
| 100.0000 | 0.0000 |

## Cost Sensitivity: modal_constant

| ratio | loss |
| --- | --- |
| 1.0000 | 7728.0000 |
| 2.0000 | 15168.0000 |
| 5.0000 | 37488.0000 |
| 10.0000 | 74688.0000 |
| 100.0000 | 744288.0000 |

## Cost Sensitivity: nemotron-3.5-lightning

| ratio | loss |
| --- | --- |
| 1.0000 | 0.0000 |
| 2.0000 | 0.0000 |
| 5.0000 | 0.0000 |
| 10.0000 | 0.0000 |
| 100.0000 | 0.0000 |

## Cost Sensitivity: qwen3.8-27b

| ratio | loss |
| --- | --- |
| 1.0000 | 0.0000 |
| 2.0000 | 0.0000 |
| 5.0000 | 0.0000 |
| 10.0000 | 0.0000 |
| 100.0000 | 0.0000 |

## Cost Sensitivity: reconforge-1.7b

| ratio | loss |
| --- | --- |
| 1.0000 | 0.0000 |
| 2.0000 | 0.0000 |
| 5.0000 | 0.0000 |
| 10.0000 | 0.0000 |
| 100.0000 | 0.0000 |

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
| blind_enumerator | 0.0400 | 900 |
| deepseek-v4-flash | not measured (no stated confidence) | 900 |
| modal_constant | 0.0400 | 900 |
| nemotron-3.5-lightning | not measured (no stated confidence) | 900 |
| qwen3.8-27b | not measured (no stated confidence) | 900 |
| reconforge-1.7b | not measured (no stated confidence) | 900 |
| rule_oracle | 0.0000 | 900 |

## Floors and ceiling

| Arm | pass@1 | Loss | ECE |
| --- | --- | --- | --- |
| modal_constant | 0.2533 | 7728.0000 | 0.0400 |
| blind_enumerator | 0.2533 | 7728.0000 | 0.0400 |
| rule_oracle | 1.0000 | 0.0000 | 0.0000 |

## Paired intervals (reconciliation; task bootstrap, 10000 resamples, Holm-adjusted within family)

| A | B | loss A-B | 95% CI | err-rate A-B | 95% CI | family | p (Holm) | separated | rank-disagreement share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| modal_constant | blind_enumerator | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | reference_controls | 1.0000 | no | 0.0000 |
| modal_constant | rule_oracle | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | reference_controls | 0.0024 | yes | 0.0000 |
| modal_constant | reconforge-1.7b | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| modal_constant | qwen3.8-27b | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| modal_constant | nemotron-3.5-lightning | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| modal_constant | deepseek-v4-flash | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| blind_enumerator | rule_oracle | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | reference_controls | 0.0024 | yes | 0.0000 |
| blind_enumerator | reconforge-1.7b | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| blind_enumerator | qwen3.8-27b | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| blind_enumerator | nemotron-3.5-lightning | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| blind_enumerator | deepseek-v4-flash | 7728.0000 | [6233.3700, 9352.8300] | 0.7467 | [0.7000, 0.7900] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| rule_oracle | reconforge-1.7b | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| rule_oracle | qwen3.8-27b | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| rule_oracle | nemotron-3.5-lightning | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| rule_oracle | deepseek-v4-flash | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| reconforge-1.7b | qwen3.8-27b | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| reconforge-1.7b | nemotron-3.5-lightning | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| reconforge-1.7b | deepseek-v4-flash | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| qwen3.8-27b | nemotron-3.5-lightning | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| qwen3.8-27b | deepseek-v4-flash | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |
| nemotron-3.5-lightning | deepseek-v4-flash | 0.0000 | [0.0000, 0.0000] | 0.0000 | [0.0000, 0.0000] | none (stub arm) | n/a | n/a (stub arm, not a measurement) | 0.0000 |

## Honest Limits

1. synthetic data only; severity costs are contested, sourced inputs

2. STUB RUN: the runner is gold-keyed by task id, so every model scores perfectly by construction. These are not model results. Set LOSSBENCH_API_KEY for real inference.

3. floor and ceiling arms (modal_constant, blind_enumerator, rule_oracle) are key-free reference points, not models; an interval between two of them shows the instrument can separate arms, it is not evidence for H1

4. intervals resample tasks within one generated suite (one suite seed); they do not cover variation across suite seeds or across model samples

5. the reconciliation prompt does not state every rule its verifier applies (amount tolerance, value-date rule); see docs/CLAIMS.md

6. paired intervals, STUB PIPELINE SMOKE OUTPUT: Model arms in this run are the gold-keyed stub (answers looked up by task id), not models. A comparison that involves one is arithmetic on the answer key, not a measurement: it is listed with measurement=false, belongs to no multiplicity family, and its 'separated' flag is null. Only reference_vs_reference comparisons are measurements here.

7. paired intervals, family `reference_controls`: Holm over 12 comparisons across all cost profiles; best attainable Holm-adjusted p 0.0024 against alpha 0.05; 8 separated.

8. H1: no class-eligible pair: H1 is not tested by this run (arm classes: {'modal_constant': 'reference', 'blind_enumerator': 'reference', 'rule_oracle': 'reference', 'reconforge-1.7b': 'stub', 'qwen3.8-27b': 'stub', 'nemotron-3.5-lightning': 'stub', 'deepseek-v4-flash': 'stub'}).
