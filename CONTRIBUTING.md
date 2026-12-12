# Contributing to LossBench

LossBench is evidence-governed research software. Contributions are reviewed
through pull requests; do not push directly to `main`.

## Before editing

1. Read `AGENTS.md` (for agent-operated lanes), `README.md`, `docs/CLAIMS.md`,
   `docs/PLAN-STATUS.md`, and the relevant entries in `docs/DECISIONS.md`.
2. Treat frozen protocols, frozen harness bytes, stored completions, seeds,
   and completed result artifacts as immutable. A protocol or evidence-rule
   change needs a dated decision entry before affected outcomes are inspected.
3. Do not fabricate model output, human review, external adoption, pricing,
   publication state, credentials, or validation evidence. Stub and replay
   outputs must remain labelled as pipeline or re-score artifacts.
4. Keep secrets out of the tree. Do not commit customer data, tenant names,
   real payment or settlement records, tokens, or personal data.

## Local validation

Use Python 3.11 or newer and run the narrowest relevant test first. Before a
pull request is ready, run:

```sh
make validate
```

When a change affects reproducibility evidence or published numbers, also run
the relevant offline gate named in `AGENTS.md` (`make artifact-check` or
`make reproduce`) and report exactly what was run. Do not describe a focused
pytest invocation as the full validation suite.

## Publication boundary

Agents and contributors must not upload to PyPI or Hugging Face, contact an
external evaluation service, create or move tags, or claim that live external
artifacts were updated unless the maintainer explicitly authorizes and performs
that action. Local dry-run payload construction is validation machinery only.
