.PHONY: validate lint typecheck test test-core install determinism artifact-check severity-construct reproduce stakes

RUN := artifacts/2026-12-05T003713-openai_compat-seed7-steps1

install:
	uv sync --dev
	@# Hardened python>=3.11.14 (uv-managed builds) skips .pth files carrying
	@# the macOS hidden flag that uv sets, silently breaking editable installs.
	@# Inject the src dir via sitecustomize.py instead: processed at startup,
	@# immune to uv re-syncs rewriting .pth files.
	@printf '%s\n' 'import os, sys' '' '_src = "$(CURDIR)/src"' \
	  'if os.path.isdir(_src) and _src not in sys.path:' \
	  '    sys.path.insert(0, _src)' \
	  > "$$(uv run --no-sync python -c 'import sysconfig; print(sysconfig.get_paths()["purelib"])')/sitecustomize.py"

lint:
	uv run ruff check src tests scripts packaging examples

typecheck:
	uv run mypy

test:
	uv run pytest

test-core:
	uv run pytest -m "not frozen_experiment"

determinism:
	@# Two full runs from the same seed must produce byte-identical report.md,
	@# intervals and contamination certificates (the determinism gate the
	@# design requires). Runtime metadata (generated_at, durations) is
	@# excluded. Private mktemp dirs: a fixed /tmp path is shared by every
	@# checkout on the machine and lets two jobs compare each other's runs.
	@set -e; a=$$(mktemp -d); b=$$(mktemp -d); trap 'rm -rf "$$a" "$$b"' EXIT; \
	uv run python -m scripts.full_run --out "$$a" --seed 7 --n-tasks 99; \
	uv run python -m scripts.full_run --out "$$b" --seed 7 --n-tasks 99; \
	uv run python -m scripts.check_determinism "$$a" "$$b"

severity-construct:
	@# Rebuild the deterministic stored-completion sensitivity evidence with
	@# zero model calls; tests/test_severity_construct.py pins byte-exact output.
	@# The immutable artifact's provenance hash locks the historical replay
	@# module bytes, so the v2 prompt condition recorded by its source run is
	@# pinned here rather than by editing those locked bytes.
	LOSSBENCH_PROMPT_VERSION=2 uv run python scripts/severity_construct_analysis.py

artifact-check:
	@# The committed artifact must be what the code at HEAD produces: rerun
	@# its exact configuration and compare (modulo runtime metadata), and
	@# check that the revision it records is an ancestor of HEAD. Historical
	@# replay scripts whose bytes are themselves locked in artifact provenance
	@# receive their recorded v2 prompt condition through the environment;
	@# that is replay pinning, not a new measurement or artifact rewrite.
	@set -e; a=$$(mktemp -d); trap 'rm -rf "$$a"' EXIT; \
	uv run python -m scripts.check_artifact --regenerate-into "$$a"; \
	uv run python scripts/operational_loss_replay.py --check; \
	LOSSBENCH_PROMPT_VERSION=2 uv run python scripts/contamination_input_only_audit.py --check; \
	uv run python scripts/contamination_minhash_audit.py --check; \
	uv run python experiments/finance_v2/contamination_prefreeze_design.py --check; \
	uv run python experiments/finance_v2/contamination_prefreeze_gate.py --expect-fail-closed --report "$$a/finance_v2_prefreeze_gate.json"; \
	LOSSBENCH_PROMPT_VERSION=2 uv run python scripts/cost_risk_replay.py --check; \
	uv run python scripts/dataset_composition.py --check; \
	uv run python scripts/output_contract_sensitivity_doc.py --check; \
	uv run python -m experiments.prompt_ladder_delta.run --check

reproduce: artifact-check
	@# The headline from committed artifacts: replay above, then rebuild the
	@# validity annex the README table reads, then the figure and the table.
	@set -e; t=$$(mktemp -d); trap 'rm -rf "$$t"' EXIT; \
	uv run python -m lossbench.scoring.h1_validity $(RUN) > "$$t/h1_validity.json"; \
	uv run python -c "import json,sys; a=json.load(open('$$t/h1_validity.json')); b=json.load(open('$(RUN)/h1_validity.json')); sys.exit(0 if a==b else 'h1_validity.json does not rebuild')"
	uv run python scripts/make_readme_figure.py --check
	uv run pytest -q tests/test_readme_numbers.py
	LOSSBENCH_PROMPT_VERSION=2 uv run python scripts/stakes_usd.py --check
	uv run python -m experiments.related_work_h2h.run --check

stakes:
	uv run python scripts/stakes_usd.py

validate: lint typecheck test
