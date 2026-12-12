# LossBench — Hugging Face dataset packaging

This directory builds the payload for the `caiotheodoro/lossbench-finance-v1`
dataset repo and uploads it. `publish.py` is the only code here that writes to
the Hub.

## What each file is for

| File | Purpose |
|---|---|
| `eval.yaml` | Registration manifest template for HF Community Evals — **not currently shipped**; see below |
| `dataset_card_template.md` | Card template; `build_dataset_card` renders it into the payload `README.md` |
| `exporter.py` | `build_eval_yaml`, `build_dataset_card`, `validate_eval_yaml`, `tasks_to_jsonl` |
| `artifact_governance.py` | Fail-closed secret/PII-shaped-content scanner and machine-readable redistribution contract |
| `publish.py` | Builds the payload and uploads it |
| `publish_space.py` | Publishes the control-plane demo Space |
| `README.md` | This file: publish procedure and current publication status |

## Publish procedure

```sh
hf auth login                                    # or set HF_TOKEN
uv run python packaging/hf/publish.py --dry-run  # build locally, inspect
uv run python packaging/hf/publish.py            # create repo and upload
# equivalent module form:
uv run python -m scripts.publish_hf --dry-run
```

Run the script **by path**, or use the module shim `python -m
scripts.publish_hf`. `uv run python -m packaging.hf.publish` does not
work: the PyPI `packaging` package shadows this directory on module
resolution, and giving this directory an `__init__.py` would shadow the real
`packaging` for everything else run from the repo root.

`--per-domain` is a validated test/debug size override, not a mechanism for
pairing a full-size leaderboard with a smaller eval split. It must be at
least 1, and the build refuses before writing the payload when the selected
leaderboard's `n_tasks` exceeds the number of eval rows that would ship.
It has no semantic upper bound beyond that coherence check; do not use it as
evidence of a full-size publication.

The redistribution scanner can also be run against an already built payload
without uploading anything:

```sh
uv run python packaging/hf/artifact_governance.py /tmp/lossbench-hf
```

`publish.py`:

1. Regenerates both splits from their seeds — eval is seed **7** at 1,000
   tasks per domain, train is seed **101** at 500 per domain (the split
   layout fixed in `docs/DECISIONS.md` D002). The eval split is exactly the
   suite the pre-registered seed-7 measurement was scored on.
2. Refuses to upload unless train/eval signature overlap is exactly 0.0.
3. Discovers the run to render by scanning `artifacts/<run_id>/`
   subdirectories, preferring the most recent **complete publishable
   real-inference** run (`runner: openai_compat`, `partial: false`, valid
   single-shot metadata, nonempty semantically valid model rows and matching
   provenance) over partial runs, malformed real boards, stubs and replays.
   `--run-dir` overrides the choice, but an explicit directory that does not
   exist or lacks `leaderboard.json` fails fast rather than silently producing
   a no-results payload. A stub run is never rendered as results: it is
   gold-keyed by task id, so the card says no results are published instead of
   showing a table.
4. Requires the run's `leaderboard.json`, `runconfig.json` and `report.md`
   whenever a real results table is rendered, content-matches their run
   metadata (`run_id`, seed, task count, trials, step count, cost model,
   model ids and report generation metadata), and copies all three into
   `results/` byte-for-byte. Missing, non-regular, unreadable or mismatched
   provenance fails closed before output generation and also makes the board
   non-publishable for discovery ranking; filesystem mtimes are not used. A
   directory or permission failure at a required path is a controlled
   publication error, not a traceback. Rendered or copied rates must be finite
   and in [0, 1], expected loss and recorded nonnegative measurements must be
   finite and nonnegative, and strict JSON parsing rejects `NaN`/`Infinity`
   rather than printing them as measurements. Rates must also be jointly
   coherent: single-step parse and provider-error outcomes are disjoint,
   pass@1/pass@k and pass^k obey their subset ordering, a single-trial pass
   requires a parsed outcome, and multi-trial rows must satisfy the nested
   counting inequality implied by trial-0, any-of-k and all-of-k success:
   `parse_rate >= pass_at_k / trials + ((trials - 1) * pass_k) / trials` when
   `pass_at_k` is present, and `parse_rate >= pass_at_1 / trials +
   ((trials - 1) * pass_k) / trials` when it is absent. An absent leaderboard
   `trials` key is rendered and analyzed as exactly one trial; `max_steps`
   must be the integer 1, not a boolean, float, string, null or omission. A
   board carrying any regime provenance must carry the complete exact
   `lossbench-run-regime-v1` oracle-free single-shot stamp on the document
   and every row, with matching runconfig and report fields; partial,
   mismatched, schema-recovery, oracle-feedback, retry-assisted, or explicit
   legacy stamps fail closed. Completely under-stamped immutable legacy boards
   are labelled as under-stamped legacy evidence rather than newly stamped
   measurements. Numeric
   `retry_assisted_pass` is impossible at `max_steps=1`; `null` is the
   explicit non-measurement. On a board marked complete (`partial: false`),
   pass rates must be representable as counts over `n_tasks` and parse/error
   rates as counts over `n_tasks * trials`; boards marked partial are exempt
   because their completed denominator is ambiguous. If `n_tasks` is absent,
   those count-grid checks cannot be evaluated and are skipped rather than
   invented. Rate comparisons use a
   1e-12 tolerance and scaled-count grid checks use a 1e-8 tolerance.
   Required `leaderboard.json`, `runconfig.json` and `report.md` entries must
   be regular files, never symlinks. A truly absent path is distinct from
   malformed presence: dangling and looping symlinks are present but invalid,
   not missing. A symlinked parent directory or explicit `--run-dir` used only
   as a locator is accepted and canonicalized before deriving `run_id`; the
   same canonicalization applies to a symlinked run directory discovered under
   the artifact root. The three artifact file entries themselves must be
   canonical regular files.
   Provenance scalar comparisons compare key presence, exact JSON type and
   value. Integer 1 does not match boolean true or float 1.0; explicit null
   does not match an absent key. Joint absence in both leaderboard and
   runconfig is the only legacy-absence case; it is not evidence that either
   file records the value. In discovery, a readable leaderboard with ordinary
   JSON syntax errors remains undiscoverable because its runner cannot be
   established; strict/non-standard constants or malformed real boards are
   handled under the malformed-evidence rules above.
   The archived `report.md` is the immutable historical artifact of its run;
   where its honest-limits text predates a correction, the card carries a dated
   erratum next to the table rather than editing the artifact.
5. Validates publication metadata wiring before copying it: `pyproject.toml`
   must carry the source license expression/file and readme, `CITATION.cff`
   must match the package version/license/repository, `CHANGELOG.md` must
   retain an Unreleased section and must not invent a release section for the
   package version, `CONTRIBUTING.md` must carry evidence/publication
   boundaries, and `metrics/definitions.md` must carry the complete shared
   metric-contract fragments. Those exact bytes are copied into the staged
   payload (with definitions under `metrics/`). Copying the changelog is a
   provenance/audit wiring step, not a package-release or live-publication
   claim. Requires the rendered dataset card to carry the license link, attribution,
   provenance, human-override, scanning and no-autonomous-money-movement
   boundary text; writes `artifact_governance.json`; validates its exact
   license, provenance and use boundaries; and scans every redistributed
   filename and every regular UTF-8 file in the
   complete staged payload (including copied result artifacts, copied
   publication documents and the manifest)
   for secret-shaped and PII-shaped content. JSONL rows are also parsed so
   malformed rows and Unicode-escape-obfuscated values fail closed, and finance
   entity fields must keep the reviewed synthetic fixture shape (uppercase
   institution-style names with an entity suffix, the corruption placeholder
   `X`, or an explicitly empty repair field). The scanner is non-redacting and
   has no automated exception path:
   one hit, a symlink, a non-regular file, binary/non-UTF-8 content, or an
   unreadable file aborts before the staging tree can replace the output or be
   uploaded. Scanner errors report rule and location only, never the matched
   bytes. This is a conservative tripwire for redistribution hygiene, not a
   proof that no personal data exists in every possible form.
6. Emits no `eval.yaml`. The only manifest shape this repo can produce is
   the shape the Hub rejects at push-time validation, and the schema the Hub
   wants needs `lossbench` added to HF's `evaluation_framework` enum first
   (blocker B-3). Until then the dataset ships as a plain dataset. Do not
   "fix" this by emitting the new schema early — the benchmark listing is
   beta and allow-listed. (Note: the `hf-publication-specs.md` file older
   revisions of these comments cite is not in the tree; the constraint is
   recorded here and in `publish.py`.)

The payload is built completely in a temporary sibling directory and replaces
an existing output tree only after validation, rendering, generation and all
writes succeed. A malformed leaderboard therefore cannot delete a previous
local payload; the final directory replacement uses a same-directory backup
because POSIX cannot atomically replace one nonempty directory with another.

## Dataset repo layout

```
lossbench-finance-v1/
├── README.md              # rendered dataset card
├── CHANGELOG.md           # exact source change-log bytes; not a release claim
├── CITATION.cff           # software citation metadata matching pyproject version/license
├── CONTRIBUTING.md        # contribution and evidence boundaries
├── artifact_governance.json # scan/provenance/license/use-boundary contract
├── contamination_certificate.json
├── cost_models.json
├── metrics/
│   └── definitions.md     # shared metric contract consumed by cards/renderers
├── data/
│   ├── eval.jsonl         # seed 7, 3,000 tasks (the measured split)
│   └── train.jsonl        # seed 101, 1,500 tasks
└── results/
    ├── leaderboard.json   # the discovered run's scores, byte-for-byte
    ├── runconfig.json     # its recorded configuration and provenance
    └── report.md          # its report, byte-for-byte
```

The payload uses one default config. Each JSONL line is one JSON object; after
parsing that line once, `initial_state` and `gold` are nested objects/dicts.
Consumers must not pass either field through a second JSON decoder. The dataset
card carries the same decode instruction.

## Current publication status (2026-12-05)

**The live dataset at `huggingface.co/datasets/caiotheodoro/lossbench-finance-v1`
is stale and must not be cited.** It predates the pre-registered measurement
and carries, among other things: the retracted automated divergence claim
("opposite orders" crossover language), `False-success` zeros rendered as if
they were measurements, eval rows generated under prompt version 1 from seed
777 (a split no run was ever scored on), and an `eval.yaml` whose shape the
Hub's own validation rejects.

**The external block, exactly:** republishing requires a Hugging Face write
token for the `caiotheodoro` account. No such credential exists in CI or in
the maintainers' automation environment, and no agent run may fabricate one.
Nothing in this repository claims the live dataset has been republished; the
fix here is that `publish.py --dry-run` now builds a payload that is correct
and ready to upload the moment a maintainer runs it with credentials:

```sh
uv run python packaging/hf/publish.py --dry-run   # inspect /tmp/lossbench-hf
uv run python packaging/hf/publish.py             # uploads; needs hf auth login
```

The payload is byte-deterministic for a fixed code revision and artifact
byte set, independent of source filesystem mtimes
(`tests/test_publication.py::test_build_payload_is_byte_deterministic` and
`test_payload_independent_of_source_mtimes`), so what the dry run shows is
what the upload writes.

## Versioned releases

Tag `v0.1.0` already exists as a lightweight source tag at commit
`6dd23ed762f6ff99c0da30b7ea1ff0d446b5de6f` (2026-08-27). It predates the
December seed-7 measurement and is **not** a results tag, a dataset-publication
tag, or evidence that the current payload is live. A future publication must
therefore use a new immutable tag rather than reusing or moving `v0.1.0`.
When the first current publication happens:

1. Republish the dataset as above and record the dataset-repo commit SHA the
   Hub reports.
2. Create a new annotated publication tag for the code revision that produced
   the payload; the payload is a pure function of code revision plus the
   committed run artifacts, so that new tag is the citation unit.
3. Pin that SHA in the dataset card's `dataset.revision` field in place of
   `main` (see `exporter.build_eval_yaml` notes) when Community Evals
   registration unblocks.
4. Never move a tag. A corrected publication is a new tag and a new dataset
   commit, with the correction noted in `CHANGELOG.md` and `docs/DECISIONS.md`.

## Contamination and training exports

`tasks_to_jsonl` serializes via `model_dump_json` but **never writes the
`signature` field** (the eval-set identity hash). Use it for training splits
only; eval-set signatures must not appear in any artifact an adopter could
fine-tune on. Eval sets are screened by the exact contamination monitor before
each release, and the payload certificate also carries the finite-split
input-state MinHash measurement (5-character shingles, 128 permutations,
coefficient seed 11, threshold 0.8). The repository-level committed audit is
`derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json`;
read its histogram and probe controls before interpreting any count. MinHash
similarity is not semantic decontamination and is not by itself proof of copying.
Note the gold labels (`gold`, `severity`) do ship in plaintext in
`data/eval.jsonl`: this is an open reference benchmark, and the dataset card
says so — third-party leaderboard submissions should be treated as
self-reported.
