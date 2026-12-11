---
license: $license_name
pretty_name: $benchmark_id
language:
  - en
task_categories:
  - text-generation
size_categories:
  - 1K<n<10K
tags:
  - finance
  - back-office
  - agents
  - expected-loss
  - severity-weighted
  - verifier-as-oracle
  - structured-outputs
configs:
  - config_name: default
    default: true
    data_files:
      - split: eval
        path: data/eval.jsonl
      - split: train
        path: data/train.jsonl
---

# $benchmark_id

$description

## Overview

| | |
|---|---|
| Task count | $task_count |
| Domains | $domains |
| License | $license_name |

## Tasks

Each task is an agentic back-office scenario with a deterministic seed, an
executable verifier, and a gold outcome. Tasks are grouped by domain; every
task carries a business severity band, a difficulty score, and a reference
cost model. Models are ranked by expected loss under a cost model, not by raw
accuracy alone.

## Row format

Each line of `data/eval.jsonl` and `data/train.jsonl` is one JSON object. After
parsing the line once, `initial_state` and `gold` are already nested
objects/dicts; do not pass either field through a second JSON decoder:

```python
import json

with open("data/eval.jsonl", encoding="utf-8") as handle:
    row = json.loads(next(handle))

initial_state = row["initial_state"]  # already a dict
gold = row["gold"]                    # already a dict
```

The export omits the eval-set `signature` field as deliberate contamination
hygiene; its absence is not a malformed row.

## License

This dataset is released under the
[$license_name license]($license_url). The
generator and control-plane source code are separately licensed under
[Apache-2.0](https://www.apache.org/licenses/LICENSE-2.0) in the source
repository. Dataset attribution: LossBench contributors.

## Use boundaries

The benchmark rows are synthetic seeded fixtures, not observed customer,
bank, payment, or settlement records. They are not payment instructions,
settlement instructions, credentials, or authorizations.

LossBench evaluation and control-plane outputs are recommendations for
controlled experiments only. Any production adaptation must preserve human
override and require a human operator to authorize every payment, settlement,
or other movement of money. Do not connect this benchmark or the examples to
payment rails as an autonomous execution loop.

Before publication, the complete staged payload is scanned for secret-shaped
and PII-shaped content; any hit aborts redistribution. This is a conservative
tripwire, not a proof that every possible form of personal data is absent.

## Severity taxonomy

Every task is labeled with exactly one severity band:

$severity_bullets

Severity bands describe the business impact of failure and are assigned at
generation time, never inferred from model outputs.

## Severity composition

$severity_composition_table

## Cost models

Severity costs are **pluggable inputs**, not constants of the dataset. Each
cost model maps severity bands to business error costs K(σ); the dataset ships
reference cost models ($cost_model_ids) and adopters may register their own.
Loss numbers therefore depend on the chosen cost model, and conclusions must
be shown across a K range — sweeping the severity-cost scale as well as the
pass@k window — so that rankings do not silently depend on one arbitrary
operating point.

The serialized `escalate_cost` field is exactly `c_human`, the cost of one
human review. Under `review-cost-semantics-v1`, an explicit EXCEPTION verdict
on a clean reconciliation MATCH task is a false-positive review and is priced
once at `c_human`, rather than as the task's LOW severity band; other failed
outcomes retain their severity cost. Frozen finance-v1 leaderboard losses are
not rewritten by this forward sensitivity semantics.

## Results

$results_table

## Coverage

$coverage_note

## Honest limits

$honest_limits

## Contamination policy

$contamination_policy

## Reproducibility

$reproducibility_notes

## Contact

$contact
