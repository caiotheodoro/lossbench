.PHONY: validate lint test install determinism artifact-check severity-construct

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

test:
	uv run pytest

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
	uv run python scripts/severity_construct_analysis.py

artifact-check:
	@# The committed artifact must be what the code at HEAD produces: rerun
	@# its exact configuration and compare (modulo runtime metadata), and
	@# check that the revision it records is an ancestor of HEAD.
	@set -e; a=$$(mktemp -d); trap 'rm -rf "$$a"' EXIT; \
	uv run python -m scripts.check_artifact --regenerate-into "$$a"

validate: lint test
