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
| Canonical dataset repository | `caiotheodoro/lossbench-finance-v1` |

LossBench finance-v1 is a synthetic benchmark for agentic finance back-office
tasks. Rows are grouped into reconciliation, payment-repair, and settlement
domains. Each row has deterministic input state, a model-visible prompt,
mechanical gold outcome, severity band, difficulty score, cost-model reference,
and verifier identity. Models are ranked by expected loss under explicit cost
models, not by raw accuracy alone.

This card is generated publication machinery. It does not assert that a
dataset-repository revision, package-index release, or source release tag has
been created by this render.

## Quick Start

The publication machinery in this repository revision does not perform a
package-index or release-tag upload. For that reason this example does not use
`pip install lossbench`; it installs the exact source revision that rendered
this card, plus the `datasets` client:

```bash
python -m pip install "git+https://github.com/caiotheodoro/lossbench.git@$source_revision"
python -m pip install datasets
```

The `datasets` client is a consumer dependency, not a locked LossBench runtime
dependency. Repository HF-client regression coverage is conditional on that
optional client being installed; this card does not claim universal
fresh-clone HF regression coverage in environments where those tests skip.

Then load the canonical dataset and score one already constructed prediction
with the domain verifier:

```python
from datasets import load_dataset

from lossbench.costs.registry import load_cost_profile
from lossbench.generate.reconciliation import verifier_reconciliation
from lossbench.hf_rows import validate_hf_rows
from lossbench.schema import Task

rows = load_dataset("caiotheodoro/lossbench-finance-v1")

# load_dataset returns Arrow-normalized rows, not exact raw JSONL objects.
# Validate the complete ordered eval split against canonical finance-v1 row
# provenance, normalize only documented Arrow artifacts, then take the first
# admitted row. Arbitrary, mutated, reduced, reordered, duplicated, or
# provenance-less rows are outside this consumer contract and fail closed.
eval_rows = validate_hf_rows(rows["eval"], split="eval")
row = eval_rows[0]

# Normalized rows already contain nested objects. Do not decode them a second time.
assert isinstance(row["initial_state"], dict)
assert isinstance(row["gold"], dict)
assert isinstance(row["available_tools"], list)
assert isinstance(row["severity"], str)
assert isinstance(row["difficulty"], float)
assert isinstance(row["seed"], int)

if row["domain"] != "reconciliation":
    raise ValueError("this minimal example expects the first eval row to be reconciliation")

task = Task.model_validate(row)
prediction = {"verdict": "MATCH", "exception_type": None}
passed = verifier_reconciliation(task, prediction)
profile = load_cost_profile("flat")
loss = 0.0 if passed else profile.cost(task.severity)

print({"task_id": row["id"], "passed": passed, "severity": row["severity"], "loss": loss})
```

The hard-coded prediction is only a type-and-scoring example, not a model
measurement. Benchmark evidence must come from a declared harness regime over
the complete task-by-trial matrix; see `metrics/definitions.md` in this payload
for the shared metric contract. In particular, pass@1, best-of-k pass@k, and
all-of-k pass^k are different metrics, and retry-assisted output is not pass@1
evidence.

## Tasks

Each task is an agentic back-office scenario with a deterministic seed, an
executable verifier, and a gold outcome. Every task carries a business severity
band, a difficulty score, and a reference cost model. The eval split is seed 7
at 1,000 tasks per domain in a full-size payload; the train split is seed 101
at 500 tasks per domain. A reduced `--per-domain` debug payload changes the
eval row count and is not evidence of a full-size publication.

## Row format

There are two related but distinct consumer row forms:

1. **Raw JSONL serialization.** Each line of `data/eval.jsonl` and
   `data/train.jsonl` is one serialized JSON object. This is the canonical
   export shape: optional absent keys stay absent, cross-domain keys are not
   unioned into a row, and calendar dates are strings.
2. **HF/Arrow-normalized rows.** Rows returned by `datasets.load_dataset` are
   materialized through Arrow schema unification. Absent optional nested keys
   can appear with null values (for example `prior_bookings=None`), keys from
   other domains can be unioned into `initial_state` and `gold` as nulls,
   variant-detail keys can be null-filled, and date-looking strings can be
   inferred as timestamp/date objects. These are loader artifacts of the row
   representation, not additional exported task semantics.

For HF/Arrow rows, use `lossbench.hf_rows.validate_hf_rows(rows, split=...)`
for a complete split, or `lossbench.hf_rows.normalize_hf_row(row, split=...)`
for row-level canonical admission, before `Task` validation or verifier use.
The adapter is canonical-only publication machinery for the full-size eval and
train splits, not a general repair path for arbitrary provenance-less rows or
reduced debug payloads. It removes only domain-, variant-, and path-aware
schema-unification nulls and converts date/midnight timestamp objects only at
documented calendar-date paths. It does not recursively delete unknown nulls,
accept tuples, or use generic string coercion for wrong scalar date types.
After shape normalization it loads only the versioned immutable canonical
digest artifact packaged with LossBench. Runtime admission never calls
`generate_suite`, the mutable extension registry, or process-local generator
state, and it accepts no caller-supplied manifest, path, or hash override. It
admits only exact canonical rows by deterministic object digest linked to the
canonical raw-row byte digest. Complete-split validation also requires the
exact ordered digest sequence, so missing, duplicated, reordered, or extra rows
fail closed. The immutable digests are local consumer provenance evidence only:
they are not evidence of live Hub publication, a dataset-repository revision,
a package-index release, a source tag, external review, or external adoption.

Arrow schema unification cannot distinguish an optional key absent in raw JSON
from an explicit raw JSON null after both become null. The adapter does not
pretend that lossy representation preserves that distinction. Canonical rows
never use those ambiguous optional explicit nulls, and exact canonical
admission is the safety boundary; mutations invisible after Arrow unification
are outside what any Arrow-only consumer can detect. Direct raw JSONL use does
not go through this adapter: explicit `prior_bookings:null` and wrong scalar
date types remain malformed fail-closed input. Raw JSONL rows may be parsed
once and validated directly without this adapter.

Each line of `data/eval.jsonl` and `data/train.jsonl` is one serialized JSON
object. After parsing the line once, `initial_state` and `gold` are already nested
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

### Top-level row fields

| Field | Exported type | Meaning |
|---|---|---|
| `id` | string | deterministic task identifier |
| `domain` | string | one of `reconciliation`, `payment_repair`, or `settlement` |
| `prompt` | string | complete model-visible task prompt |
| `initial_state` | object/dict | verifier-visible structured input state; exact nested shape depends on `domain` as documented below |
| `available_tools` | list of strings | tool names made available to the evaluated agent |
| `policy_id` | string | identifier of the stated operating policy |
| `gold` | object/dict | deterministic reference outcome fields; exact keys depend on `domain` |
| `severity` | string enum | exactly one of `LOW`, `MEDIUM`, `HIGH`, or `CRITICAL` |
| `verifier` | string | import path/name of the deterministic verifier contract |
| `cost_model_ref` | string | reference cost-model identifier |
| `difficulty` | number/float | generator-assigned difficulty score |
| `seed` | integer | generation seed |

`signature` is deliberately absent from every exported row.

### Nested `initial_state` shapes

Type names below are raw JSON/Python types produced after one JSON decode, or
equivalently HF/Arrow rows after canonical admission through `normalize_hf_row`.
They are not a claim that un-normalized or unvalidated `load_dataset` rows have
exactly these key-presence and scalar types. Monetary and exposure quantities
are serialized as decimal strings, not floats.

| Domain/path | Exported type and shape |
|---|---|
| reconciliation `initial_state.ledger` | object; string fields `reference`, `amount`, `currency`, `counterparty`, `beneficiary`, `value_date`, `booking_date` |
| reconciliation `initial_state.statement` | object or null; when an object, the same string fields as `ledger` |
| reconciliation `initial_state.prior_bookings` | optional list of strings; absent on most rows |
| payment_repair `initial_state.payment` | object; string fields `reference`, `amount`, `currency`, `debtor`, `debtor_name`, `creditor`, `creditor_name`, `instruction_type`, `value_date` |
| payment_repair `initial_state.exception_signal` | object with string field `signal` and object field `detail` |
| payment_repair `initial_state.exception_signal.detail` | variant object keyed by the signal: `reason` string; or `watchlist_hit` string plus integer `risk_score`; or `source_value_date` string; or `source_amount` string; or `missing_field` string plus `source_creditor_name` string when the missing field is `creditor_name` (otherwise `missing_field` alone); or `prior_reference` string plus float `match_score` |
| settlement `initial_state.trade` | object; string fields `trade_id`, `currency_pair`, `notional`, `counterparty`, `counterparty_exposure`, `counterparty_limit`, `nostro`, `value_date`, `booking_date` |
| settlement `initial_state.settlement_signal` | object with string field `signal` and object field `detail` |
| settlement `initial_state.settlement_signal.detail` | variant object keyed by the signal: integer `principal_legs`, boolean `pvp`, string `window`; or string `breach_amount`, `exposure`, `limit`; or integer `delay_days`, string `expected_settlement`; or string `confirmation_sender`, integer `days_missing`; or string `instruction_counterparty`, string `trade_counterparty`; or boolean `confirmation_received`, string `expected_settlement`, string `status` |

### Nested `gold` shapes

| Domain/path | Exported type and shape |
|---|---|
| reconciliation `gold` | object with string `verdict` and `exception_type` as string or null |
| payment_repair `gold` | object with string `verdict`, string `exception_type`, boolean `repair_safe`, and string `repair` |
| settlement `gold` | object with string `verdict`, `exception_type` as string or null, and string `exposure_class` |

## Curation and annotation

Rows are programmatically curated synthetic fixtures. Domain generators sample
the input state, construct exactly one targeted exception or clean case, render
the prompt, compute the mechanical reference outcome from the input-state rules,
and retain tasks whose deterministic verifier agrees with that construction.
No human annotators, customer reviewers, bank staff, or external annotator pool
labeled these rows. Human annotation instructions are therefore not applicable;
the annotation contract is the executable generator-plus-verifier code and the
decision log in the source repository.

The oracle is internal deterministic self-verification. It is not independently
implemented labeling, expert review, or externally supplied ground truth.
Mechanical correctness inside the synthetic ontology is not evidence that the
tasks represent real bank operations.

## Bias and limitations

1. **Synthetic sampling bias.** Tasks are generated, not observed. They are
   representative of back-office workloads by construction and citation, not by
   sampling real operations.
2. **Self-verification boundary.** Ground truth is mechanical: the verifier
   recomputes the answer from `initial_state` alone and generation enforces
   agreement rather than measuring independent labeling accuracy.
3. **Severity-construct fragility.** Severity bands are generation-time
   business-impact labels, not measured losses. Results conditional on those
   labels can be sensitive to defensible severity reassignments.
4. **Cost-model dependence.** Severity costs are contested inputs, not dataset
   constants. Conclusions must be shown across a cost range rather than at one
   arbitrary operating point.
5. **Open-label contamination boundary.** Gold labels and severity ship in
   plaintext. The eval set can be fingerprinted, and third-party leaderboard
   submissions are self-reported unless independently audited.
6. **Narrow coverage.** Finance-v1 covers three synthetic finance back-office
   domains and the disclosed seeds/splits only; it is not general finance,
   general agentic capability, or production operational evidence.
7. **Token-cost boundary.** Endpoint token spend is not operational loss and
   does not measure local compute cost. Legacy internal accounting must not be
   rendered as a consumer price.
8. **Measurement-scope boundary.** Published scores describe only the exact
   declared harness regime, models, seeds, task coverage, retry behavior, and
   cost model recorded beside them. They are not live-service adoption or human
   validation evidence.

Additional evidence-specific caveats supplied by the renderer:

$honest_limits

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

## Contamination policy

$contamination_policy

## Reproducibility

$reproducibility_notes

The immutable canonical digest artifact is reproducibility-checked by
regenerating canonical rows in a fresh isolated Python subprocess from the
pristine shipped source contract and comparing the complete artifact bytes
exactly. That check is validation machinery, not a benchmark measurement,
model inference, training, or live publication evidence. The artifact cannot
embed the hash of the source commit that contains it; no same-commit
self-reference is claimed.

The shared metric definitions shipped beside this card are in
`metrics/definitions.md`; the source change log is shipped as `CHANGELOG.md`;
citation metadata is shipped as `CITATION.cff`. These files are copied bytes
from the source revision that built the payload, not evidence of a package
release or live external publication.

## Contact

$contact
