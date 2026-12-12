"""Publish the LossBench suite to the Hugging Face Hub.

The only code in this repo that writes to the Hub. Everything it uploads is
regenerated from seeds at publish time, so the dataset is a pure function of
(generator version, seed, n_tasks) rather than a blob that has to be trusted.

    uv run python packaging/hf/publish.py --dry-run
    uv run python packaging/hf/publish.py --repo caiotheodoro/lossbench-finance-v1
    # equivalent module form: uv run python -m scripts.publish_hf --dry-run

(The `-m packaging.hf.publish` form does not work: the PyPI `packaging`
package shadows this directory, and making this directory a package would
shadow it back for everything else. Run the script by path.)

Requires HF_TOKEN in the environment, or a prior `hf auth login`.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import os
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import tomllib
import uuid
from pathlib import Path

import yaml

from lossbench.canonical_hf_artifact import CANONICAL_HF_PROMPT_VERSION
from lossbench.contamination.minhash import audit_summary_only, audit_task_inputs
from lossbench.contamination.monitor import monitor_report
from lossbench.costs.registry import load_cost_profile
from lossbench.generate import DOMAINS, generate_suite
from lossbench.generate.prompt import PROMPT_VERSIONS, pinned_prompt_version
from lossbench.hf_rows import (
    CANONICAL_EVAL_PER_DOMAIN,
    CANONICAL_EVAL_SEED,
    CANONICAL_TRAIN_PER_DOMAIN,
    CANONICAL_TRAIN_SEED,
)
from lossbench.metrics.contract import (
    validate_metric_contract_metadata,
    validate_same_sample_row,
)
from lossbench.metrics.dataset_composition import (
    critical_outcome_evidence,
    dataset_composition_document,
    render_card_composition_table,
)
from lossbench.run.pricing import TOKEN_COST_SCHEMA, price_source_fields_valid
from lossbench.run.regimes import (
    LEGACY_HARNESS_ID,
    REGIME_STAMP_KEYS,
    RUN_REGIME_SCHEMA,
    oracle_free_run_metadata,
    reject_nested_regime_keys,
)
from lossbench.schema import Severity
from lossbench.util.strict_json import strict_json_loads

_REPO_ROOT = Path(__file__).resolve().parents[3]
_HERE = _REPO_ROOT / "packaging" / "hf"

# Canonical Hub target: caiotheodoro/lossbench-finance-v1.
# Split layout fixed by docs/DECISIONS.md D002: train seed 101 at 500 tasks
# per domain, eval seed 7 at 1,000 per domain. The eval split is the suite
# the pre-registered seed-7 measurement was scored on, so a leaderboard
# produced by that run covers the shipped eval tasks exactly. (An earlier
# revision shipped eval seed 777 at 400 per domain, which no run was ever
# scored on; the coverage note then described a prefix of a suite the scores
# did not come from.)
TRAIN_SEED = CANONICAL_TRAIN_SEED
EVAL_SEED = CANONICAL_EVAL_SEED
TRAIN_PER_DOMAIN = CANONICAL_TRAIN_PER_DOMAIN
EVAL_PER_DOMAIN = CANONICAL_EVAL_PER_DOMAIN
DEFAULT_REPO = "caiotheodoro/lossbench-finance-v1"
LICENSE = "cc-by-4.0"
COST_MODELS = ["flat", "reconciliation", "principal_risk", "review_heavy"]
SEVERITY_BANDS = ["LOW", "MEDIUM", "HIGH", "CRITICAL"]


def _source_revision() -> str:
    """Return the clean source commit that may be pinned in a rendered card.

    The Quick Start pins a commit rather than an index release. Pinning HEAD
    while tracked publication machinery differs from HEAD would point readers
    at bytes that did not render the card, so a dirty tracked tree fails
    closed instead of receiving a fallback or invented revision.
    """

    def git(*args: str) -> str:
        completed = subprocess.run(
            ["git", *args],
            cwd=_REPO_ROOT,
            check=False,
            capture_output=True,
            text=True,
        )
        if completed.returncode != 0:
            raise ValueError(
                "publication payload requires a git checkout with a readable source revision"
            )
        return completed.stdout.strip()

    revision = git("rev-parse", "HEAD")
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError(f"git HEAD is not a lowercase commit SHA: {revision!r}")
    if git("status", "--porcelain", "--untracked-files=no"):
        raise ValueError(
            "tracked source tree is dirty; refusing to pin a commit that does "
            "not contain the exact publication machinery being rendered"
        )
    return revision


_PUBLICATION_DOCUMENTS = (
    ("CHANGELOG.md", Path("CHANGELOG.md")),
    ("CITATION.cff", Path("CITATION.cff")),
    ("CONTRIBUTING.md", Path("CONTRIBUTING.md")),
    ("metrics/definitions.md", Path("metrics/definitions.md")),
)


def _regular_source_file(relative: str) -> Path:
    """Return a canonical regular tracked-file source or fail publication closed."""
    path = _REPO_ROOT / relative
    if path.is_symlink() or not path.is_file():
        raise ValueError(f"required publication document is not a regular file: {relative}")
    return path


def _validate_publication_documents() -> None:
    """Validate package/citation/changelog/metric-contract wiring before copying.

    This is a consistency gate, not a release claim. The changelog is required
    to retain an Unreleased section and must not invent a release section for
    the package version merely because packaging metadata carries that version.
    """

    project = tomllib.loads(_regular_source_file("pyproject.toml").read_text(encoding="utf-8"))[
        "project"
    ]
    version = project.get("version")
    if not isinstance(version, str) or not version:
        raise ValueError("pyproject.toml project.version must be a non-empty string")
    if project.get("readme") != "README.md":
        raise ValueError("pyproject.toml must wire README.md as the package readme")
    license_value = project.get("license")
    if license_value != "Apache-2.0":
        raise ValueError("pyproject.toml must carry SPDX license expression Apache-2.0")
    if "LICENSE" not in project.get("license-files", []):
        raise ValueError("pyproject.toml must wire LICENSE as a license file")

    citation_text = _regular_source_file("CITATION.cff").read_text(encoding="utf-8")
    citation = yaml.safe_load(citation_text)
    if not isinstance(citation, dict):
        raise ValueError("CITATION.cff must be a YAML mapping")
    if citation.get("cff-version") != "1.2.0" or citation.get("type") != "software":
        raise ValueError("CITATION.cff must be CFF 1.2.0 software metadata")
    if citation.get("version") != version:
        raise ValueError("CITATION.cff version must match pyproject.toml")
    if citation.get("license") != "Apache-2.0":
        raise ValueError("CITATION.cff license must match the source license")
    if citation.get("repository-code") != "https://github.com/caiotheodoro/lossbench":
        raise ValueError("CITATION.cff repository-code must name the source repository")

    changelog = _regular_source_file("CHANGELOG.md").read_text(encoding="utf-8")
    if not changelog.startswith("# Changelog\n") or "## [Unreleased]" not in changelog:
        raise ValueError("CHANGELOG.md must retain a # Changelog heading and Unreleased section")
    release_heading = re.compile(rf"^## \[{re.escape(version)}\]", re.MULTILINE)
    if release_heading.search(changelog):
        raise ValueError(
            f"CHANGELOG.md contains a [{version}] release heading; this publication "
            "path may not infer or fabricate package-release state"
        )

    contributing = _regular_source_file("CONTRIBUTING.md").read_text(encoding="utf-8")
    for fragment in ("make validate", "frozen", "must not upload to PyPI or Hugging Face"):
        if fragment not in contributing:
            raise ValueError(f"CONTRIBUTING.md is missing required boundary text: {fragment}")

    definitions = _regular_source_file("metrics/definitions.md").read_text(encoding="utf-8")
    for fragment in (
        "lossbench-same-sample-metrics-v1",
        "pass@1",
        "pass^k",
        "Expected calibration error",
        "Contamination measurement contract",
        "Token cost is not operational loss",
        "lossbench-run-regime-v1",
    ):
        if fragment not in definitions:
            raise ValueError(
                f"metrics/definitions.md is missing required contract text: {fragment}"
            )


def _stage_publication_documents(out: Path) -> None:
    """Copy the exact source documents that a future authorized upload ships."""
    _validate_publication_documents()
    for source_relative, destination_relative in _PUBLICATION_DOCUMENTS:
        source = _regular_source_file(source_relative)
        destination = out / destination_relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, destination)


def _load_exporter():
    """Load the sibling exporter by path; packaging/ is not an importable package."""
    spec = importlib.util.spec_from_file_location("lossbench_hf_exporter", _HERE / "exporter.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _load_artifact_governance():
    """Load the sibling redistribution scanner/boundary contract by path."""
    spec = importlib.util.spec_from_file_location(
        "lossbench_hf_artifact_governance", _HERE / "artifact_governance.py"
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _suite(seed: int, per_domain: int):
    """Generate rows for the immutable canonical HF artifact's prompt condition.

    The committed canonical digest artifact is prompt-v2 provenance. A newer
    default prompt version governs future runs, not this immutable consumer
    artifact, so publication-row generation pins the canonical version
    explicitly rather than inheriting process state.
    """
    with pinned_prompt_version(CANONICAL_HF_PROMPT_VERSION):
        tasks = []
        for domain in DOMAINS:
            tasks.extend(generate_suite(domain, seed=seed, n_tasks=per_domain))
        return tasks


_REGIME_IDENTITY_KEYS = tuple(key for key in REGIME_STAMP_KEYS if key != "max_steps")


def _legacy_understamped_regime(data: dict) -> bool:
    """Whether the board is a pre-regime immutable max_steps=1 artifact."""

    return not any(key in data for key in _REGIME_IDENTITY_KEYS)


def _validate_regime_stamps(data: dict) -> None:
    """Reject an absent partial stamp or a non-clean stamped regime.

    A completely absent stamp is the immutable legacy case. It may be rendered
    only with the explicit under-stamped caveat; it is never silently relabelled.
    A stamped document must match the oracle-free single-shot metadata exactly
    to be publishable as a current clean measurement.
    """

    present = [key for key in _REGIME_IDENTITY_KEYS if key in data]
    if not present:
        if data.get("metric_mode", "single_shot") != "single_shot":
            raise ValueError(
                "under-stamped leaderboard metric_mode does not match its one-call legacy shape"
            )
        return
    missing = sorted(set(REGIME_STAMP_KEYS) - set(data))
    if missing:
        raise ValueError("leaderboard has partial regime provenance; missing " + ", ".join(missing))
    if data["regime_schema"] != RUN_REGIME_SCHEMA:
        raise ValueError(
            f"leaderboard regime_schema={data['regime_schema']!r} is not {RUN_REGIME_SCHEMA}"
        )
    if data["harness_id"] == LEGACY_HARNESS_ID:
        raise ValueError(
            "explicit legacy frozen-harness evidence is not publishable as a "
            "current single-shot measurement"
        )
    expected = oracle_free_run_metadata(1)
    mismatched = [
        f"{key}: {data.get(key)!r} != {expected[key]!r}"
        for key in REGIME_STAMP_KEYS
        if key not in data
        or type(data[key]) is not type(expected[key])
        or data[key] != expected[key]
    ]
    if mismatched:
        raise ValueError(
            "leaderboard regime provenance does not describe the oracle-free "
            "clean single-shot regime: " + "; ".join(mismatched)
        )
    if data.get("metric_mode") not in (None, "single_shot"):
        raise ValueError("leaderboard metric_mode does not match the stamped single_shot regime")


def _require_single_shot(data: dict) -> None:
    """Refuse to publish a leaderboard whose retry setting is unknown or > 1.

    The card labels the pass column pass@1 and calls the run single-shot. A
    run with corrective retries leaks the verifier's verdict (an input-blind
    enumerator passes ~0.9 at 8 steps), so it must not be published under
    that label, and a leaderboard that does not record ``max_steps`` must not
    be assumed to be single-shot.
    """
    if "max_steps" not in data:
        raise ValueError(
            "leaderboard.json does not record max_steps; refusing to describe it "
            "as single-shot. Regenerate it with scripts/full_run.py."
        )
    if not _is_int(data["max_steps"], minimum=1) or data["max_steps"] != 1:
        raise ValueError(
            f"leaderboard.json has invalid max_steps={data['max_steps']!r}; only the "
            "integer 1 is publishable as single-shot. retry-assisted runs have no pass@1."
        )
    _validate_regime_stamps(data)


def _is_int(value, *, minimum: int = 0) -> bool:
    return isinstance(value, int) and not isinstance(value, bool) and value >= minimum


def _validate_leaderboard_shape(data: dict) -> None:
    """Validate metadata the card arithmetic depends on, before rendering it.

    The publisher accepts historical artifacts with optional keys absent, but a
    present key must mean exactly one thing. In particular coverage positions
    are only well-defined when ``n_tasks`` is split evenly across domains.
    """
    _require_single_shot(data)
    if "n_tasks" in data and (
        not _is_int(data["n_tasks"], minimum=1) or data["n_tasks"] % len(DOMAINS) != 0
    ):
        raise ValueError(
            f"leaderboard n_tasks={data['n_tasks']!r} is invalid: it must be a "
            f"positive integer divisible by {len(DOMAINS)}"
        )
    if "seed" in data and data["seed"] is not None and not _is_int(data["seed"]):
        raise ValueError(f"leaderboard seed={data['seed']!r} is not an integer")
    if "trials" in data and not _is_int(data["trials"], minimum=1):
        raise ValueError(f"leaderboard trials={data['trials']!r} must be a positive integer")
    if "partial" in data and not isinstance(data["partial"], bool):
        raise ValueError("leaderboard partial must be true or false when present")
    if data.get("partial") is True and not isinstance(data.get("partial_note"), str):
        raise ValueError(
            "partial leaderboard must carry a partial_note explaining the incompleteness"
        )
    if "partial_note" in data and not isinstance(data["partial_note"], str):
        raise ValueError("leaderboard partial_note must be a string when present")


def _is_finite_number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _validate_rate(row: dict, index: int, key: str, *, allow_none: bool = False) -> None:
    """Require a present rate-like metric to be finite and inside [0, 1]."""
    if key not in row:
        return
    value = row[key]
    if value is None and allow_none:
        return
    if not _is_finite_number(value) or not 0.0 <= float(value) <= 1.0:
        raise ValueError(
            f"leaderboard model row {index} field {key} must be a finite rate "
            f"between 0 and 1, got {value!r}"
        )


def _validate_nonnegative(row: dict, index: int, key: str, *, allow_none: bool = False) -> None:
    """Require a present nonnegative measurement to be finite."""
    if key not in row:
        return
    value = row[key]
    if value is None and allow_none:
        return
    if not _is_finite_number(value) or float(value) < 0.0:
        raise ValueError(
            f"leaderboard model row {index} field {key} must be a finite "
            f"nonnegative number, got {value!r}"
        )


_RATE_COMPARE_TOLERANCE = 1e-12


def _validate_fraction_grid(row: dict, index: int, key: str, denominator: int, unit: str) -> None:
    """Require a complete-run rate to be a count over its declared denominator.

    Rates are emitted as binary floats, so this is a small numerical tolerance
    around an integer count, not exact decimal equality. Partial/interrupted
    boards skip this check because their completed denominator is ambiguous.
    """
    value = row.get(key)
    if value is None:
        return
    scaled = float(value) * denominator
    if abs(scaled - round(scaled)) > 1e-8:
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible: {key}="
            f"{float(value):.12g} is not a count over {denominator} {unit}"
        )


def _validate_joint_metric_coherence(data: dict, row: dict, index: int) -> None:
    """Reject rows whose rates cannot describe one trial-outcome measurement.

    Marginal range checks are not enough. In the harness a successful final
    outcome is parsed by construction (``matched = parse_ok and verifier``).
    In the publishable single-step configuration, a provider-error outcome is
    not a parsed outcome. pass@1 is success on trial 0, pass@k is any success
    among the first k trials, and pass^k is all of the first k trials
    succeeding; therefore all-of-k success is a subset of trial-0 success, and
    trial-0 success is a subset of best-of-k success. These ordering
    relations are metric definitions, not fitted expectations.
    """
    parse_rate = row.get("parse_rate")
    error_rate = row.get("error_rate")
    if (
        parse_rate is not None
        and error_rate is not None
        and float(parse_rate) + float(error_rate) > 1.0 + _RATE_COMPARE_TOLERANCE
    ):
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible: parse_rate + "
            f"error_rate is {float(parse_rate) + float(error_rate):.12g}, exceeding 1 "
            "even though parse and provider-error outcomes are disjoint"
        )

    pass_at_1 = float(row["pass_at_1"])
    pass_k = float(row["pass_k"])
    if pass_k > pass_at_1 + _RATE_COMPARE_TOLERANCE:
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible: pass_k={pass_k:.12g} "
            f"exceeds pass_at_1={pass_at_1:.12g}, but all-of-k success implies "
            "trial-0 success"
        )
    pass_at_k = row.get("pass_at_k")
    if pass_at_k is not None and pass_at_1 > float(pass_at_k) + _RATE_COMPARE_TOLERANCE:
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible: pass_at_1="
            f"{pass_at_1:.12g} exceeds pass_at_k={float(pass_at_k):.12g}, but "
            "trial-0 success is included in best-of-k success"
        )

    # The card prints an absent trials key as one trial, so absent metadata is
    # held to the same coherence contract as explicit trials=1. In multi-trial
    # runs there is no equality, but nested subset/counting inequalities still
    # hold. Trial-0 successes contribute pass_at_1*n_tasks parsed outcomes;
    # all-of-k-success tasks are already inside that set and contribute exactly
    # trials-1 additional successful outcomes per task; tasks in pass@k but not
    # trial-0 success contribute at least one further outcome each. parse_rate
    # is over all trials*n_tasks outcomes.
    trials = data.get("trials", 1)
    if trials == 1:
        if abs(pass_at_1 - pass_k) > _RATE_COMPARE_TOLERANCE:
            raise ValueError(
                f"leaderboard model row {index} is jointly impossible for trials=1: "
                f"pass_at_1={pass_at_1:.12g} differs from pass_k={pass_k:.12g}, "
                "but both are the same single-trial quantity"
            )
        if pass_at_k is not None and abs(pass_at_1 - float(pass_at_k)) > _RATE_COMPARE_TOLERANCE:
            raise ValueError(
                f"leaderboard model row {index} is jointly impossible for trials=1: "
                f"pass_at_1={pass_at_1:.12g} differs from pass_at_k="
                f"{float(pass_at_k):.12g}, but both are the same single-trial quantity"
            )
    if (
        parse_rate is not None
        and trials == 1
        and pass_at_1 > float(parse_rate) + _RATE_COMPARE_TOLERANCE
    ):
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible for trials=1: "
            f"pass_at_1={pass_at_1:.12g} exceeds parse_rate={float(parse_rate):.12g}, "
            "but a successful single-shot outcome must parse"
        )
    if parse_rate is not None:
        base_successes = float(pass_at_k) if pass_at_k is not None else pass_at_1
        minimum_parsed = base_successes / trials + ((trials - 1) * pass_k) / trials
        if minimum_parsed > float(parse_rate) + _RATE_COMPARE_TOLERANCE:
            raise ValueError(
                f"leaderboard model row {index} is jointly impossible: successful "
                f"trial outcomes require parse_rate >= {minimum_parsed:.12g}, "
                f"but parse_rate={float(parse_rate):.12g}; for trials=1 a successful "
                "single-shot outcome must parse"
            )

    if data.get("max_steps") == 1 and row.get("retry_assisted_pass") is not None:
        raise ValueError(
            f"leaderboard model row {index} is jointly impossible: retry_assisted_pass "
            "is numeric even though max_steps=1 has no retry-assisted measurement"
        )

    # Complete-run pass rates are task counts and parse/error rates are trial
    # counts. Interrupted partial boards are exempt because their completed
    # denominator is not recoverable from the leaderboard metadata alone.
    if data.get("partial") is False and isinstance(data.get("n_tasks"), int):
        n_tasks = data["n_tasks"]
        for key in ("pass_at_1", "pass_k", "pass_at_k", "retry_assisted_pass"):
            _validate_fraction_grid(row, index, key, n_tasks, "tasks")
        trial_denominator = n_tasks * trials
        for key in ("parse_rate", "error_rate"):
            _validate_fraction_grid(row, index, key, trial_denominator, "trial outcomes")


def _validate_metric_version_contract(data: dict) -> None:
    """Validate same-sample metric metadata before a leaderboard is rendered."""
    version = data.get("metric_version", 1)
    if not _is_int(version, minimum=1) or version not in (1, 2):
        raise ValueError(f"leaderboard metric_version={version!r} is not supported")
    if version == 1:
        if "metric_contract" in data:
            raise ValueError("metric-version-1 historical rows must not carry metric_contract")
        return
    if not _is_int(data.get("trials"), minimum=1):
        raise ValueError("metric-version-2 leaderboard requires a positive integer trials field")
    validate_metric_contract_metadata(data)


def _validate_row_regime(data: dict, row: dict, index: int, row_kind: str = "model") -> None:
    """Require row provenance to match the leaderboard's stamped regime."""

    stamped_doc = not _legacy_understamped_regime(data)
    present = [key for key in REGIME_STAMP_KEYS if key in row]
    if not stamped_doc:
        if present:
            raise ValueError(
                f"leaderboard {row_kind} row {index} carries regime provenance that "
                "the under-stamped document does not"
            )
        return
    if len(present) != len(REGIME_STAMP_KEYS):
        missing = sorted(set(REGIME_STAMP_KEYS) - set(present))
        raise ValueError(
            f"leaderboard {row_kind} row {index} has incomplete regime provenance; "
            f"missing {', '.join(missing)}"
        )
    mismatched = [
        key
        for key in REGIME_STAMP_KEYS
        if key not in row or type(row[key]) is not type(data.get(key)) or row[key] != data.get(key)
    ]
    if mismatched:
        raise ValueError(
            f"leaderboard {row_kind} row {index} regime fields do not match the "
            f"document: {', '.join(mismatched)}"
        )


def _validate_no_nested_regime_provenance(data: dict) -> None:
    """Reject regime-looking keys outside the declared flat stamp schema."""

    shell = {key: value for key, value in data.items() if key not in {"models", "floors"}}
    reject_nested_regime_keys(shell, "leaderboard document")
    rows = list(data.get("models", [])) if isinstance(data.get("models"), list) else []
    floors = data.get("floors")
    if isinstance(floors, list):
        rows.extend(floors)
    for index, row in enumerate(rows):
        if isinstance(row, dict):
            reject_nested_regime_keys(row, f"leaderboard row {index}")


def _validate_results_rows(data: dict) -> None:
    """Fail explicitly when a real-results table cannot be rendered exactly.

    Type-numeric is not sufficient for a publication metric: Python's JSON
    codec historically admits NaN, and a rate above 1 is not a measurement the
    card can truthfully print. Validate the semantic domain of every rendered
    number before any output tree is replaced.
    """
    _validate_leaderboard_shape(data)
    _validate_metric_version_contract(data)
    _validate_no_nested_regime_provenance(data)
    if not isinstance(data.get("models"), list) or not data["models"]:
        raise ValueError(
            "leaderboard.json is marked openai_compat but has no model rows; "
            "refusing to render the malformed measurement as a no-results card"
        )
    for key in ("cost_model", "generated_at"):
        if key not in data:
            raise ValueError(f"leaderboard.json does not record {key}")
        if not isinstance(data[key], str) or not data[key].strip():
            raise ValueError(f"leaderboard.json field {key} must be a non-empty string")
    required = {"model_id", "severity_weighted_loss", "pass_at_1", "pass_k"}
    for index, row in enumerate(data["models"]):
        if not isinstance(row, dict) or not required <= set(row):
            missing = sorted(required - set(row)) if isinstance(row, dict) else sorted(required)
            raise ValueError(f"leaderboard model row {index} is missing required fields: {missing}")
        if not isinstance(row["model_id"], str) or not row["model_id"]:
            raise ValueError(f"leaderboard model row {index} has an invalid model_id")
        _validate_row_regime(data, row, index)
        _validate_nonnegative(row, index, "severity_weighted_loss")
        if data.get("metric_version", 1) >= 2:
            validate_same_sample_row(row, index, data["trials"])
        _validate_rate(row, index, "pass_at_1")
        _validate_rate(row, index, "pass_k")
        # pass_at_k/retry_assisted_pass are copied with the leaderboard even
        # when the card does not render them. None is a valid explicit
        # non-measurement for retry_assisted_pass in a single-shot run and for
        # ECE when confidence was not stated; it is never a valid parse/error
        # rate or pass_at_k value.
        _validate_rate(row, index, "pass_at_k")
        _validate_rate(row, index, "retry_assisted_pass", allow_none=True)
        _validate_rate(row, index, "ece", allow_none=True)
        _validate_rate(row, index, "parse_rate")
        _validate_rate(row, index, "error_rate")
        has_legacy_cost = "total_cost" in row
        has_token_cost = "mean_token_cost_usd_per_task" in row
        if has_legacy_cost and has_token_cost:
            raise ValueError(
                f"leaderboard model row {index} carries both ambiguous legacy "
                "total_cost and mean_token_cost_usd_per_task"
            )
        _validate_nonnegative(row, index, "total_cost")
        if has_token_cost:
            raw_reporting = data.get("cost_reporting")
            if (
                not isinstance(raw_reporting, dict)
                or raw_reporting.get("schema") != TOKEN_COST_SCHEMA
            ):
                raise ValueError(
                    f"leaderboard model row {index} carries mean_token_cost_usd_per_task "
                    "without the token-cost reporting schema"
                )
            if raw_reporting.get("rates_are_live_verified") is not False:
                raise ValueError(
                    "leaderboard cost_reporting must explicitly record "
                    "rates_are_live_verified: false"
                )
            raw_models = raw_reporting.get("models")
            model_report = (
                raw_models.get(row["model_id"], {}) if isinstance(raw_models, dict) else {}
            )
            if not isinstance(model_report, dict) or not model_report:
                raise ValueError(f"leaderboard model row {index} has no cost-rate provenance entry")
            token_cost = row["mean_token_cost_usd_per_task"]
            unmetered_status = "not_applicable_unmetered_endpoint_no_token_rate"
            priced_status = "priced_from_user_supplied_rate_attestation"
            if token_cost is None:
                if model_report.get("status") != unmetered_status:
                    raise ValueError(
                        f"leaderboard model row {index} mean_token_cost_usd_per_task "
                        "may be null only when cost_reporting declares an unmetered endpoint"
                    )
                if (
                    model_report.get("rate_source") is not None
                    or model_report.get("rate_date") is not None
                ):
                    raise ValueError(
                        f"leaderboard model row {index} unmetered endpoint must not "
                        "carry a token rate source/date"
                    )
            else:
                if model_report.get("status") != priced_status:
                    raise ValueError(
                        f"leaderboard model row {index} numeric token cost lacks "
                        "priced-rate provenance status"
                    )
                if not price_source_fields_valid(
                    model_report.get("rate_date"), model_report.get("rate_source")
                ):
                    raise ValueError(
                        f"leaderboard model row {index} numeric token cost lacks "
                        "a valid rate source/date attestation"
                    )
                _validate_nonnegative(row, index, "mean_token_cost_usd_per_task")
        _validate_nonnegative(row, index, "mean_duration_ms")
        _validate_joint_metric_coherence(data, row, index)

    floors = data.get("floors", [])
    if floors is not None:
        if not isinstance(floors, list):
            raise ValueError("leaderboard floors must be a list when present")
        for floor_index, floor_row in enumerate(floors):
            if not isinstance(floor_row, dict):
                raise ValueError("leaderboard floor rows must be objects")
            _validate_row_regime(data, floor_row, floor_index, row_kind="floor")

        flag_present = "false_success_applicable" in row
        rate_present = "false_success_rate" in row
        flag = row.get("false_success_applicable")
        if flag_present and not isinstance(flag, bool):
            raise ValueError(
                f"leaderboard model row {index} field false_success_applicable "
                f"must be true or false when present, got {flag!r}"
            )
        if flag is True:
            if not rate_present or row["false_success_rate"] is None:
                raise ValueError(
                    f"leaderboard model row {index} marks false success applicable "
                    "but carries no measured false_success_rate"
                )
            _validate_rate(row, index, "false_success_rate")
        elif rate_present and row["false_success_rate"] is not None:
            # A stale numeric rate beside false_success_applicable=False is
            # tolerated for historical rows but still must be a plausible rate;
            # with no flag at all a non-null rate is ambiguous and cannot be
            # interpreted without guessing.
            if not flag_present:
                raise ValueError(
                    f"leaderboard model row {index} carries a non-null "
                    "false_success_rate without false_success_applicable"
                )
            _validate_rate(row, index, "false_success_rate")

    # Optional measurement fields have row-level schema too. If some rows carry
    # a metric and others omit the key, treating the rows as one comparable
    # table would silently hide part of the measurement metadata; refuse rather
    # than render or copy that ambiguity selectively.
    optional_schema_keys = (
        "pass_at_k",
        "retry_assisted_pass",
        "ece",
        "parse_rate",
        "error_rate",
        "false_success_rate",
        "false_success_applicable",
        "total_cost",
        "mean_token_cost_usd_per_task",
        "mean_duration_ms",
        "severity_weighted_loss_mean_per_trial",
        "severity_weighted_loss_raw_sum",
    )
    for key in optional_schema_keys:
        present = [key in row for row in data["models"]]
        if any(present) and not all(present):
            raise ValueError(f"leaderboard model rows inconsistently record optional field {key}")

    fs_flags = [row.get("false_success_applicable") for row in data["models"]]
    if any(flag is True for flag in fs_flags) and not all(flag is True for flag in fs_flags):
        raise ValueError(
            "leaderboard model rows inconsistently mark false_success_applicable; "
            "refusing to render a column whose meaning differs by row"
        )

    if data.get("metric_version", 1) >= 2:
        floors = data.get("floors", [])
        if not isinstance(floors, list):
            raise ValueError("metric-version-2 leaderboard floors must be a list when present")
        for floor_index, floor_row in enumerate(floors):
            if not isinstance(floor_row, dict):
                raise ValueError("metric-version-2 leaderboard floor rows must be objects")
            validate_same_sample_row(floor_row, floor_index, data["trials"])


def _real_results_shape(data: dict | None) -> bool:
    return bool(data and data.get("runner") == "openai_compat" and data.get("models"))


def _publishable_real_measurement(data: dict, leaderboard: Path) -> bool:
    """Whether discovery may treat a board as a renderable real measurement.

    Publishability includes the mandatory provenance set. Without that, a
    newer unprovenanced board can outrank an older valid board merely to fail
    closed after suppressing the card that could have been rendered.
    """
    if not _real_results_shape(data) or not isinstance(data.get("models"), list):
        return False
    try:
        _validate_results_rows(data)
        _require_matching_provenance(leaderboard, data)
    except (ValueError, OSError):
        return False
    return True


def _reject_json_constant(value: str):
    raise ValueError(f"non-finite JSON constant {value} is not valid JSON")


def _read_regular_text(path: Path) -> str:
    """Read a required regular file, converting filesystem failure to ValueError.

    ``Path.exists()`` is true for directories and FIFOs, and readability is a
    filesystem property rather than a JSON property. Publication and discovery
    must see those states as malformed provenance instead of leaking
    IsADirectoryError/PermissionError out of ranking or the operator CLI.
    """
    try:
        if path.is_symlink():
            raise ValueError(f"{path} is a symlink; publication requires a regular artifact file")
        if not path.is_file():
            raise ValueError(f"{path} is missing or is not a regular readable file")
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        raise ValueError(f"{path} is not valid UTF-8: {exc}") from exc
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ValueError(f"{path} cannot be read: {detail}") from exc


class _StrictJsonRejection(ValueError):
    """JSON was well-formed enough to parse, but strict evidence rules rejected it."""


def _read_json_object(path: Path) -> dict:
    text = _read_regular_text(path)
    try:
        value = strict_json_loads(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON: {exc}") from exc
    except ValueError as exc:
        raise _StrictJsonRejection(f"{path} is not valid JSON: {exc}") from exc
    if not isinstance(value, dict):
        raise ValueError(f"{path} must contain a JSON object")
    return value


def _unique_report_metadata(report_text: str, keys: tuple[str, ...]) -> dict[str, list[str]]:
    """Parse machine-consumed report bullet metadata with duplicate rejection.

    A provenance key occurring twice is malformed even when one occurrence
    matches: validating only the first regex hit would silently choose one
    side of contradictory evidence.
    """

    wanted = set(keys)
    found: dict[str, list[str]] = {key: [] for key in keys}
    for match in re.finditer(r"(?m)^- ([A-Za-z][A-Za-z0-9_]*):\s*(\S+)\s*$", report_text):
        key, value = match.groups()
        if key in wanted:
            found[key].append(value)
    return found


def _require_matching_provenance(leaderboard: Path, board: dict) -> dict:
    """Require the three result files and content-match them to the board.

    Filesystem mtimes are not provenance: they change under copies, checkouts
    and archive extraction. The run configuration must agree with the scored
    leaderboard on the run identity fields, and the immutable report must carry
    the same generation timestamp and cost model. Anything else fails closed.
    """
    runconfig_path = leaderboard.parent / "runconfig.json"
    report_path = leaderboard.parent / "report.md"
    missing = []
    unusable = []
    for path in (runconfig_path, report_path):
        if path.is_symlink():
            unusable.append(
                f"{path.name} is a symlink; publication requires a regular artifact file"
            )
            continue
        try:
            mode = path.stat().st_mode
        except FileNotFoundError:
            missing.append(path.name)
        except OSError as exc:
            unusable.append(f"{path.name} cannot be inspected ({exc.strerror or exc})")
        else:
            if not stat.S_ISREG(mode):
                unusable.append(f"{path.name} is not a regular file")
    if missing or unusable:
        parts = []
        if missing:
            parts.append("missing " + ", ".join(missing))
        if unusable:
            parts.append("unusable " + ", ".join(unusable))
        raise ValueError(
            "incomplete provenance for a real results table: "
            + "; ".join(parts)
            + "; refusing to publish the leaderboard"
        )
    runconfig = _read_json_object(runconfig_path)
    mismatches = []
    try:
        reject_nested_regime_keys(runconfig, "runconfig.json")
    except ValueError as exc:
        mismatches.append(str(exc))
    missing_token = object()
    if "prompt_version" in runconfig and (
        not _is_int(runconfig["prompt_version"], minimum=1)
        or runconfig["prompt_version"] not in PROMPT_VERSIONS
    ):
        mismatches.append(
            f"prompt_version: runconfig has {runconfig['prompt_version']!r}, "
            f"expected an integer in {PROMPT_VERSIONS}"
        )
    if not isinstance(runconfig.get("model_ids"), list) or not all(
        isinstance(model_id, str) and model_id for model_id in runconfig.get("model_ids", [])
    ):
        mismatches.append("model_ids: runconfig value is not a list of non-empty strings")
    for key in (
        "run_id",
        "seed",
        "runner",
        "n_tasks",
        "trials",
        "max_steps",
        "cost_model",
        "metric_version",
        "metric_contract",
        *REGIME_STAMP_KEYS,
    ):
        expected = leaderboard.parent.name if key == "run_id" else board.get(key, missing_token)
        actual = runconfig.get(key, missing_token)
        if key in {"seed", "n_tasks", "trials", "max_steps"} and actual is not missing_token:
            minimum = 1 if key in {"n_tasks", "trials", "max_steps"} else 0
            if not _is_int(actual, minimum=minimum):
                mismatches.append(f"{key}: runconfig has {actual!r}, expected an integer scalar")
                continue
        presence_differs = (actual is missing_token) != (expected is missing_token)
        values_differ = (
            actual is not missing_token
            and expected is not missing_token
            and (type(actual) is not type(expected) or actual != expected)
        )
        if presence_differs or values_differ:
            shown_expected = "<absent>" if expected is missing_token else repr(expected)
            shown_actual = "<absent>" if actual is missing_token else repr(actual)
            mismatches.append(f"{key}: runconfig has {shown_actual}, expected {shown_expected}")
    config_model_ids = sorted(runconfig.get("model_ids", []))
    board_model_ids = sorted(row["model_id"] for row in board["models"])
    if board.get("partial") is True:
        # A budget-aborted run records every requested model in runconfig but
        # only completed models in the leaderboard. Its publishable rows must
        # be a nonempty subset of the requested set, not an exact equality.
        if not board_model_ids or not set(board_model_ids) <= set(config_model_ids):
            mismatches.append(
                "partial leaderboard model rows are not a subset of runconfig model_ids"
            )
    elif config_model_ids != board_model_ids:
        mismatches.append("model_ids do not match the leaderboard model rows")
    report_text = _read_regular_text(report_path)
    regime_keys_to_check = () if _legacy_understamped_regime(board) else REGIME_STAMP_KEYS
    metadata_keys = ("generated_at", "cost_model", *REGIME_STAMP_KEYS)
    report_metadata = _unique_report_metadata(report_text, metadata_keys)
    for key, values in report_metadata.items():
        if len(values) > 1:
            mismatches.append(
                f"report.md metadata key {key} occurs {len(values)} times; exactly once is required"
            )
    generated_values = report_metadata.get("generated_at", [])
    cost_model_values = report_metadata.get("cost_model", [])
    if not generated_values:
        mismatches.append("report.md generated_at does not match leaderboard.json")
    elif generated_values[0] != board["generated_at"]:
        mismatches.append("report.md generated_at does not match leaderboard.json")
    if not cost_model_values:
        mismatches.append("report.md cost_model does not match leaderboard.json")
    elif cost_model_values[0] != board["cost_model"]:
        mismatches.append("report.md cost_model does not match leaderboard.json")
    for key in regime_keys_to_check:
        expected = board.get(key, missing_token)
        found_values = report_metadata.get(key, [])
        if expected is missing_token:
            if found_values:
                mismatches.append(f"report.md carries unexpected regime field {key}")
            continue
        expected_text = str(expected)
        if not found_values:
            mismatches.append(f"report.md does not record regime field {key}")
        elif len(found_values) == 1 and found_values[0] != expected_text:
            mismatches.append(f"report.md {key} is {found_values[0]!r}, expected {expected_text!r}")
    if mismatches:
        raise ValueError(
            "result provenance does not match leaderboard.json: " + "; ".join(mismatches)
        )
    return runconfig


def _format_optional_metric(value) -> str:
    """Format a validated optional metric; null means explicitly unmeasured."""
    return "not measured" if value is None else f"{value:.3f}"


def _results_table(leaderboard: Path) -> tuple[str, str]:
    """Render the results table and its provenance line from a real run.

    Returns the "no results" placeholder when the run was a stub, because a
    stub run is gold-keyed by task id and every model scores perfectly by
    construction. Those numbers are not model results and must never ship.
    """
    if not leaderboard.exists() and not os.path.lexists(leaderboard):
        return ("No model results published for this revision yet.", "")
    data = _read_json_object(leaderboard)
    if data.get("runner") != "openai_compat":
        return (
            "No model results published for this revision yet. The only local "
            "run used the gold-keyed stub runner, which scores every model "
            "perfectly by construction.",
            "",
        )
    _validate_results_rows(data)
    rows = sorted(data["models"], key=lambda r: r["severity_weighted_loss"])
    # Only render columns every row actually carries. A run that was stopped
    # before the summary was written has no ECE or parse rate, and printing
    # "nan" would read as a measured value.
    # False-success is only a real measurement for CLAIM_THEN_VERIFY sources
    # (dsh/langgraph adapters). Harness-scored rows carry false_success_applicable
    # =False and a null rate; render neither as a bare 0.0 that reads as a clean
    # bill of health (issue #10). Read the flag full_run.py already computed and
    # threaded into each row -- don't re-derive it by sniffing the rate's type,
    # which can silently disagree with the flag if a future source's rate and
    # applicability signals ever diverge.
    fs_applicable = all(r.get("false_success_applicable") is True for r in rows)
    optional = [("ece", "ECE"), ("parse_rate", "Parse"), ("error_rate", "Errors")]
    extra = []
    for key, label in optional:
        if not all(key in r for r in rows):
            continue
        # ECE uses null as an explicit non-measurement when no model stated a
        # usable confidence. Omit the column when every row is unmeasured; a
        # mixed table renders the null cells as "not measured". Validation has
        # already rejected malformed non-null values.
        if key == "ece" and all(r[key] is None for r in rows):
            continue
        extra.append((key, label))
    fs_col = " | False-success" if fs_applicable else ""
    fs_sep = "|---:" if fs_applicable else ""
    metric_v2 = data.get("metric_version", 1) == 2
    if metric_v2:
        metric_header = ("Mean loss/trial", "pass^k", "pass@1")

        def metric_values(r: dict) -> tuple[str, str, str]:
            return (
                f"{r['severity_weighted_loss_mean_per_trial']:.4f}",
                f"{r['pass_k']:.3f}",
                f"{r['pass_at_1']:.3f}",
            )

    else:
        metric_header = ("Expected loss", "pass@1", "pass^k")

        def metric_values(r: dict) -> tuple[str, str, str]:
            return (
                f"{r['severity_weighted_loss']:.4f}",
                f"{r['pass_at_1']:.3f}",
                f"{r['pass_k']:.3f}",
            )

    header = (
        "| Model | "
        + " | ".join(metric_header)
        + fs_col
        + "".join(f" | {label}" for _, label in extra)
        + " |\n|---|---:|---:|---:"
        + fs_sep
        + "".join("|---:" for _ in extra)
        + "|\n"
    )
    body = "".join(
        f"| `{r['model_id']}` | "
        + " | ".join(metric_values(r))
        + (f" | {r['false_success_rate']:.3f}" if fs_applicable else "")
        + "".join(f" | {_format_optional_metric(r[key])}" for key, _ in extra)
        + " |\n"
        for r in rows
    )
    shape = ""
    if data.get("n_tasks"):
        regime_text = (
            "legacy under-stamped one-step evidence (no corrective retry was "
            "executed; predates the regime-stamp contract)"
            if _legacy_understamped_regime(data)
            else "single-shot (1 step, no corrective retry)"
        )
        shape = (
            f" {data['n_tasks']} tasks x {data.get('trials', 1)} trials, "
            + regime_text
            + (f", via {data['endpoint']}" if data.get("endpoint") else "")
            + "."
        )
    partial = f"\n\n**{data['partial_note']}**" if data.get("partial") else ""
    ranking_phrase = "mean severity-weighted loss per trial" if metric_v2 else "expected loss"
    note = (
        f"\nRanked by {ranking_phrase} under the `{data['cost_model']}` cost model, "
        f"lower is better. Seed {data.get('seed', 'not recorded')}, "
        f"generated {data['generated_at']}, "
        f"runner `{data['runner']}`.{shape}{partial}\n\n"
        + (
            "- **Mean severity-weighted loss per trial** sums the severity cost "
            "`K` of each unreviewed error over every scored trial and divides "
            "by the trial count, so a HIGH miss outweighs a pile of LOW ones. "
            "It is not accuracy.\n"
            if metric_v2
            else "- **Expected loss** charges each unreviewed error the severity cost "
            "`K` of the task it got wrong, so a HIGH miss outweighs a pile of LOW "
            "ones. It is not accuracy.\n"
        )
        + (
            "- **Same-sample pair:** the headline comparison is `pass^k` "
            "against mean severity-weighted loss per trial, both over every "
            "scored trial. `pass@1` is secondary first-trial descriptive "
            "evidence and is never a divergence metric. The raw sum is retained "
            "in the leaderboard only as secondary provenance.\n"
            if metric_v2
            else "- **Loss unit:** this metric-version-1 artifact reports the "
            "historical undivided loss sum; it is frozen provenance, not a "
            "metric-version-2 mean-per-trial measurement.\n"
        )
        + (
            "- **Legacy regime provenance:** this immutable artifact predates "
            "the regime-stamp contract. It is rendered as under-stamped "
            "one-step frozen-harness evidence, not as a newly stamped "
            "measurement.\n"
            if _legacy_understamped_regime(data)
            else "- **Evaluation regime:** oracle-free single-shot "
            "(`lossbench.eval.oracle-free.v1`); the verifier scores but sends "
            "no model-visible feedback.\n"
        )
        + "- Token cost is deliberately omitted from this card. Where a run "
        "leaderboard emits it, `mean_token_cost_usd_per_task` is endpoint API "
        "spend normalized per task under the run's trial configuration, never operational loss or "
        "local-compute cost; unmetered local endpoints are N/A rather than free. "
        "Immutable legacy `total_cost` accounting fields are not sourced per-token "
        "prices and must not be displayed as zero, free, or per-task cost.\n"
    )
    if not fs_applicable:
        note += (
            "- **False-success** is not reported: these runs use the "
            "self-verifying eval harness, where every decision is checked "
            "against gold by construction, so the "
            '"claimed done, nothing verified it" rate is a structural 0.0 '
            "rather than a measurement (issue #10). It is a real metric for "
            "the dsh / langgraph adapters.\n"
        )
    shown = {key for key, _ in extra}
    if "ece" in shown:
        note += (
            "- **ECE** is measured against the `confidence` each model reports "
            "in its own answer, which is never graded against the answer key.\n"
        )
    if shown & {"parse_rate", "error_rate"}:
        note += (
            "- **Parse** failures and **errors** both count as misses. Errors "
            "are gateway failures, not model mistakes, and are listed "
            "separately so they cannot be read as one.\n"
        )
    note += "\n" + _divergence_note(data) + "\n"
    return header + body + note, data["generated_at"]


DIVERGENCE_DISCLOSURE = (
    "**No automated divergence claim is asserted from this run.** The retired "
    "procedure named the first model pair whose `pass@1` and expected-loss "
    "rankings disagreed and called it a demonstrated crossover. That comparison "
    "was not sound: `pass@1` is scored on trial 0 only while the loss aggregate "
    "included every trial, so the two metrics were computed on different samples; "
    "and the pair was picked as the first of up to a dozen ordered pairs that fit "
    "the narrative, with no paired significance test and no multiplicity correction. "
    "Under the same-sample metric contract the only admissible accuracy/loss pair "
    "is `pass^k` reliability against mean severity-weighted loss per trial; "
    "`pass@1` is secondary descriptive evidence and is never a divergence metric. "
    "Even that admissible pair is not an automated claim here until the paired "
    "significance and multiplicity machinery required by the paper's "
    "falsifiability bar exists (issue #18)."
)


def _divergence_note(data: dict | None = None) -> str:
    """Static disclosure: this repo asserts no automated divergence claim.

    When a leaderboard is supplied, validate its same-sample metric metadata
    before returning the disclosure. The disclosure never performs pair analysis:
    pass@1 has no path into a divergence claim.

    It accepts metadata only for validation and does no per-pair analysis. The old
    implementation scanned every model pair and wrote the first accuracy/loss
    disagreement straight into the published card as a demonstrated finding --
    an unsound different-sample comparison with no significance test or
    multiplicity correction (issue #3). Metric-version-2 publication validation
    now requires the same-sample contract metadata and mean/raw loss fields
    before any table renders. This disclosure remains structurally incapable of
    emitting a per-pair claim, regardless of the rows passed to _results_table,
    until the paired bootstrap-CI + multiplicity machinery lands in issue #18.
    """
    if data is not None:
        _validate_metric_version_contract(data)
    return DIVERGENCE_DISCLOSURE


def _honest_limits(has_results: bool) -> str:
    limits = [
        "Tasks are generated, not observed. They are representative of "
        "back-office workloads by construction and citation, not by sampling.",
        "Severity costs are contested inputs, not constants. Every conclusion "
        "must be shown across a range of cost models.",
        "Ground truth is mechanical: the verifier recomputes the answer from "
        "`initial_state` alone and a task is only kept when it agrees, so "
        "verifier agreement is enforced at generation rather than measured.",
        "Prompt version 3 states the exact mechanical decision rules and the "
        "controlled valid-input domain for future generated task inputs. The "
        "immutable canonical rows in this payload "
        "remain prompt-v2 historical provenance: they state the reconciliation "
        "ladder and numeric thresholds in verifier order, but not every exact "
        "surface convention restated in v3 (exact string comparison, Decimal "
        "parsing, and beneficiary token construction). They are preserved "
        "byte-for-byte rather than rewritten, and prompt-v1/v2 outcomes are "
        "distinct prompt conditions, not like-for-like prompt-v3 measurements.",
        "Contamination controls are exact/whitespace-normalised signatures plus "
        "a bounded input-state MinHash audit. They do not establish semantic "
        "decontamination, universal paraphrase detection, or evidence about "
        "base-model pretraining data.",
    ]
    if has_results:
        limits.append(
            "Results are a single run on one seed against one gateway. Small n; "
            "treat the absolute numbers as indicative, not as a leaderboard."
        )
    return "\n".join(f"- {line}" for line in limits)


def _partial_label(data: dict) -> str:
    """Render partial exactly; an absent key is unknown, not false."""
    if "partial" not in data:
        return "unknown (partial key absent)"
    return str(bool(data.get("partial"))).lower()


def _coverage_note(data: dict | None, eval_task_count: int) -> str:
    """Disclose exactly which shipped eval rows the leaderboard covers.

    Both the runner and this publisher concatenate one block per domain. A
    smaller valid run is therefore a stratified prefix *within each domain
    block*, never a contiguous first-``n`` prefix of the concatenated file.
    Missing or wrong seed metadata makes even that positional identity unknown.
    """
    # Mirror _results_table's own gate: a stub run (gold-keyed, every model
    # scores perfectly by construction) is not a result either, and must not
    # get a Coverage section that talks about it as if it were one -- that
    # would contradict _results_table's own "no results published" line on
    # the very same card (issue #1 review).
    if not data or data.get("runner") != "openai_compat" or not data.get("models"):
        return (
            f"No leaderboard is published for this revision. All "
            f"{eval_task_count} eval tasks ship in `data/eval.jsonl`; none have "
            "published scores."
        )
    n = data.get("n_tasks")
    if n is None:
        return (
            f"The published leaderboard does not record how many of the "
            f"{eval_task_count} shipped eval tasks it was scored on. Treat its "
            "coverage as unknown."
        )
    _validate_leaderboard_shape(data)
    if n > eval_task_count:
        raise ValueError(
            f"leaderboard n_tasks={n} exceeds the shipped eval task count "
            f"{eval_task_count}; coverage cannot be established"
        )

    per_domain = n // len(DOMAINS)
    seed = data.get("seed")
    run_description = (
        f"`n_tasks={n}` ({per_domain}/domain), seed "
        f"{seed if seed is not None else 'not recorded'}, trials {data.get('trials', 1)}, "
        f"`max_steps={data['max_steps']}`, "
        + (
            "`regime: legacy under-stamped`, "
            if _legacy_understamped_regime(data)
            else "`regime: oracle-free single_shot`, "
        )
        + f"`partial: {_partial_label(data)}`"
    )
    if seed != EVAL_SEED:
        seed_text = (
            "does not record its suite seed"
            if seed is None
            else f"records suite seed {seed}, not the shipped eval seed {EVAL_SEED}"
        )
        lines = [
            f"The published leaderboard {seed_text}. It was scored on {n} tasks "
            f"({run_description}), but its coverage of the {eval_task_count} rows "
            "that ship in `data/eval.jsonl` is unknown: no positional coverage "
            "claim is established by this artifact."
        ]
    elif n == eval_task_count:
        lines = [
            f"The published leaderboard covers all {eval_task_count} eval tasks "
            f"that ship in `data/eval.jsonl`: {run_description}."
        ]
    else:
        shipped_per_domain = eval_task_count // len(DOMAINS)
        ranges = []
        for index, domain in enumerate(DOMAINS):
            start = index * shipped_per_domain
            end = start + per_domain - 1
            ranges.append(f"zero-based rows {start}–{end} in the `{domain}` block")
        pct = 100 * n / eval_task_count
        pct_text = "<0.1%" if pct < 0.1 else f"{pct:.1f}%"
        lines = [
            f"The published leaderboard covers {n} of the {eval_task_count} eval "
            f"tasks that ship in `data/eval.jsonl` — exactly {n}/{eval_task_count} "
            f"({pct_text}). It is a stratified per-domain prefix, not contiguous "
            f"rows 0–{n - 1} of the concatenated file: "
            + "; ".join(ranges)
            + f". Within each domain block these are rows 0–{per_domain - 1}. "
            f"Run metadata: {run_description}. Every other eval task has no "
            "published scores."
        ]
    if data.get("partial_note"):
        lines.append(f"Run note, verbatim: “{data['partial_note']}”")
    return "\n\n".join(lines)


def discover_run_dir(artifacts: Path) -> Path | None:
    """The run directory whose leaderboard the card should render.

    full_run writes every run into its own subdirectory
    (``artifacts/<run_id>/``), so the flat ``artifacts/leaderboard.json``
    this publisher used to read never exists and every built card reported
    \"no model results\" even with a completed real run in the tree. Pick
    the most recent complete real-inference run when one exists; otherwise
    the most recent run at all, because _results_table renders a stub or a
    replay as the honest \"no results\" text either way.
    """
    candidates = []
    if not artifacts.is_dir():
        return None
    try:
        children = sorted(artifacts.iterdir(), reverse=True)
    except OSError as exc:
        detail = exc.strerror or str(exc)
        raise ValueError(f"cannot scan artifact directory {artifacts}: {detail}") from exc
    for child in children:
        if not child.is_dir():
            continue
        # A symlinked run-directory locator is valid only as a locator. Canonicalize
        # it before deriving provenance so the alias cannot change the run identity.
        child = child.resolve()
        leaderboard_path = child / "leaderboard.json"
        try:
            os.lstat(leaderboard_path)
        except FileNotFoundError:
            continue
        except OSError:
            # The run directory or path component is unreadable. Treat the
            # path as malformed measurement evidence rather than silently
            # skipping a result-like run merely because permission was denied.
            candidates.append((2, child))
            continue
        try:
            leaderboard_mode = leaderboard_path.stat().st_mode
        except OSError:
            # Includes a dangling symlink and permission loss in a race.
            candidates.append((2, child))
            continue
        if not stat.S_ISREG(leaderboard_mode):
            candidates.append((2, child))
            continue
        try:
            board = _read_json_object(leaderboard_path)
        except _StrictJsonRejection:
            # Duplicate keys and non-finite constants are strict-evidence
            # rejections, not absence. Keep the path in the malformed rank so
            # publication fails loudly when it is the only board, without a
            # loose-parser differential that could reinterpret the evidence.
            candidates.append((2, child))
            continue
        except ValueError:
            # Ordinary syntax errors remain undiscoverable, as before. A path
            # that exists but is non-regular or unreadable is malformed even
            # though its runner metadata cannot be read.
            try:
                _read_regular_text(leaderboard_path)
            except (ValueError, OSError):
                candidates.append((2, child))
            continue
        # leaderboard.json is the scored artifact of record. runconfig.json
        # and report.md are mandatory provenance for publishability: a newer
        # board missing either file must not suppress an older renderable run
        # merely to fail closed later. Likewise, a missing `partial` key is
        # unknown rather than false, so it is never ranked as complete. A
        # malformed openai-compat board is not allowed to suppress an older
        # board that can actually be rendered.
        runner = board.get("runner") or ""
        publishable = runner == "openai_compat" and _publishable_real_measurement(
            board, leaderboard_path
        )
        rank = (
            0
            if publishable and board.get("partial") is False
            else 1
            if publishable
            else 2
            if runner == "openai_compat"
            else 3
        )
        candidates.append((rank, child))
    if not candidates:
        return None
    # Newest first inside each rank (names are UTC-timestamp-prefixed), then
    # stable-sort by rank so the best rank's newest run wins.
    candidates.sort(key=lambda item: item[1].name, reverse=True)
    candidates.sort(key=lambda item: item[0])
    return candidates[0][1]


def _canonical_run_dir(run_dir: Path | None) -> Path | None:
    """Resolve a valid run-directory locator without changing artifact identity."""
    if run_dir is not None and run_dir.is_dir():
        return run_dir.resolve()
    return run_dir


def validate_size_override(per_domain: int, artifacts: Path, run_dir: Path | None = None) -> None:
    """Reject an incoherent or unprovenanced leaderboard pairing before output."""
    if run_dir is not None:
        if not run_dir.is_dir():
            raise ValueError(f"explicit run directory does not exist: {run_dir}")
        # A symlinked run-directory locator is supported, but the artifact's
        # identity must come from the canonical target rather than the alias.
        run_dir = _canonical_run_dir(run_dir)
        assert run_dir is not None
        leaderboard_path = run_dir / "leaderboard.json"
        if not leaderboard_path.exists() and not os.path.lexists(leaderboard_path):
            raise ValueError(
                f"explicit run directory has no leaderboard.json: {run_dir}; "
                "refusing to silently publish a no-results payload"
            )
    selected = run_dir if run_dir is not None else discover_run_dir(artifacts)
    leaderboard = (
        (selected / "leaderboard.json") if selected is not None else artifacts / "leaderboard.json"
    )
    if not leaderboard.exists() and not os.path.lexists(leaderboard):
        return
    board_data = _read_json_object(leaderboard)
    if board_data.get("runner") == "openai_compat":
        _validate_results_rows(board_data)
        _require_matching_provenance(leaderboard, board_data)
    eval_task_count = per_domain * len(DOMAINS)
    if board_data.get("n_tasks") is not None and board_data["n_tasks"] > eval_task_count:
        raise ValueError(
            f"leaderboard n_tasks={board_data['n_tasks']} exceeds the shipped eval "
            f"task count {eval_task_count}; refusing to pair full scores with a "
            "smaller eval split"
        )


def _build_payload_into(
    out: Path,
    per_domain: int,
    artifacts: Path,
    run_dir: Path | None = None,
) -> dict:
    """Materialize everything the Hub repo will contain, under `out`."""
    if per_domain < 1:
        raise ValueError("per_domain must be >= 1")
    run_dir = _canonical_run_dir(run_dir)

    # Resolve and validate the scored artifact before creating the output
    # tree. In particular, a size override must never pair a leaderboard with
    # fewer shipped eval rows than it says it scored.
    validate_size_override(per_domain, artifacts, run_dir)
    selected = run_dir if run_dir is not None else discover_run_dir(artifacts)
    leaderboard = (
        (selected / "leaderboard.json") if selected is not None else artifacts / "leaderboard.json"
    )
    results_table, generated_at = _results_table(leaderboard)
    board_data = (
        _read_json_object(leaderboard)
        if leaderboard.exists() or os.path.lexists(leaderboard)
        else None
    )
    runconfig = {}
    runconfig_path = leaderboard.parent / "runconfig.json"
    report_path = leaderboard.parent / "report.md"
    if generated_at:
        # Fail closed before creating any output if the three-file provenance
        # set is absent or does not match the scored leaderboard by content.
        assert board_data is not None
        runconfig = _require_matching_provenance(leaderboard, board_data)
    exporter = _load_exporter()
    (out / "data").mkdir(parents=True, exist_ok=True)

    eval_tasks = _suite(EVAL_SEED, per_domain)
    train_tasks = _suite(TRAIN_SEED, TRAIN_PER_DOMAIN)
    exporter.tasks_to_jsonl(eval_tasks, str(out / "data" / "eval.jsonl"))
    exporter.tasks_to_jsonl(train_tasks, str(out / "data" / "train.jsonl"))

    check = monitor_report(train_tasks, eval_tasks)
    minhash = audit_summary_only(audit_task_inputs(train_tasks, eval_tasks))
    certificate = {
        "train_seed": TRAIN_SEED,
        "eval_seed": EVAL_SEED,
        "train_tasks_per_domain": TRAIN_PER_DOMAIN,
        "eval_tasks_per_domain": per_domain,
        "train_tasks": len(train_tasks),
        "eval_tasks": len(eval_tasks),
        "method": {
            "exact_signatures": (
                "SHA-256 exact task, answer-inclusive content, and gold-independent "
                "input overlap checks as defined in lossbench.contamination.monitor"
            ),
            "near_duplicate": minhash["method"],
        },
        "minhash_parameters": minhash["parameters"],
        "signature_overlap": check["overlap"],
        "content_overlap": check["content_overlap"],
        "input_overlap": check["input_overlap"],
        "minhash_near_duplicate": minhash,
        "minhash_note": (
            "bounded input-state near-duplicate measurement for this exact finite "
            "payload; high similarity is not itself proof of copying, and a low "
            "count is not semantic decontamination"
        ),
        "clean": check["clean"],
        "input_clean": check["input_clean"],
        "valid": check["overlap"] == 0.0,
    }
    if not certificate["valid"]:
        raise SystemExit(
            f"refusing to publish: train/eval signature overlap is {check['overlap']}, expected 0.0"
        )
    (out / "contamination_certificate.json").write_text(
        json.dumps(certificate, indent=2) + "\n", encoding="utf-8"
    )

    coverage_note = _coverage_note(board_data, len(eval_tasks))
    if runconfig.get("prompt_version", 1) >= 2 and generated_at:
        # report.md is the immutable historical artifact of its run and is
        # shipped byte-for-byte. Runs before the version-aware fix in
        # scripts/full_run.py carry a limitation line that was true of
        # prompt version 1 only; the card must say so next to the table
        # rather than let the archived line stand as a current limitation.
        results_table += (
            "\n*Erratum: the archived `results/report.md` below lists "
            '"the reconciliation prompt does not state every rule its verifier '
            'applies" among its honest limits. That line was true of prompt '
            f"version 1; this run used prompt version {runconfig['prompt_version']}, "
            "which broadly states the reconciliation rules in the verifier's own order "
            "(docs/DECISIONS.md D011). Later report templates only emit the line "
            "for version-1 runs.*\n"
        )
    if generated_at:
        (out / "results").mkdir(exist_ok=True)
        shutil.copyfile(leaderboard, out / "results" / "leaderboard.json")
        shutil.copyfile(runconfig_path, out / "results" / "runconfig.json")
        # report.md is shipped only after its generated_at/cost_model metadata
        # has matched this leaderboard; filesystem mtimes play no role.
        shutil.copyfile(report_path, out / "results" / "report.md")

    weights = {
        cm: {band: load_cost_profile(cm).cost(Severity(band)) for band in SEVERITY_BANDS}
        for cm in COST_MODELS
    }
    (out / "cost_models.json").write_text(
        json.dumps(weights, indent=2, default=str) + "\n", encoding="utf-8"
    )

    # Publication metadata and the shared metric contract are payload bytes,
    # not merely repository-side documentation. Validation happens before the
    # copy and the governance scan below covers the copied files as well.
    _stage_publication_documents(out)

    cost_risk_path = _REPO_ROOT / "derived-artifacts/cost-risk-replay-seed7/cost_risk_replay.json"
    critical_outcome = (
        critical_outcome_evidence(strict_json_loads(cost_risk_path.read_text(encoding="utf-8")))
        if cost_risk_path.exists()
        else None
    )
    composition = dataset_composition_document(
        {
            "eval": (EVAL_SEED, eval_tasks),
            "train": (TRAIN_SEED, train_tasks),
        },
        critical_outcome=critical_outcome,
    )
    card = exporter.build_dataset_card(
        benchmark_id="LossBench finance-v1",
        description=(
            "Severity-weighted expected-loss evaluation for agents that touch "
            "money. Three finance back-office domains, mechanical ground truth, "
            "and a contamination certificate. Models are ranked by what their "
            "mistakes cost, not by raw accuracy."
        ),
        license_name=LICENSE,
        task_count=len(eval_tasks) + len(train_tasks),
        domains=list(DOMAINS),
        severity_taxonomy=SEVERITY_BANDS,
        cost_model_ids=COST_MODELS,
        contamination_policy=(
            f"Train is seed {TRAIN_SEED} ({len(train_tasks)} rows), eval is seed "
            f"{EVAL_SEED} ({len(eval_tasks)} rows). A task signature is a SHA-256 "
            "over every field except `id`, `seed` and `signature`, so a "
            "renumbered copy of the same content still collides. Measured exact "
            f"overlap is {check['overlap']}, answer-inclusive overlap is "
            f"{check['content_overlap']}, and gold-independent input overlap is "
            f"{check['input_overlap']}; publishing is refused when exact overlap "
            "is non-zero. These signature overlaps are exact/whitespace-normalised "
            "structural checks, not semantic paraphrase detection.\n\n"
            "Near-duplication is measured, not assumed absent: the certificate "
            "carries a stdlib MinHash audit of canonical input state (5-character "
            "shingles, 128 permutations, coefficient seed 11, threshold 0.8). For "
            "this payload, "
            f"{minhash['near_duplicate_eval_rows']} of {minhash['eval_rows']} eval rows "
            f"({minhash['near_duplicate_eval_rate']:.6f}) have nearest train input-state "
            "similarity at or above 0.8. That is a bounded measurement of this "
            "generated split boundary: high similarity can arise from shared "
            "generator schema and is not by itself proof of copying; a low count "
            "is not semantic decontamination. Synthetic controls in the "
            "repository audit detect exact copies and small numeric jitter but "
            "show that broader paraphrase perturbations can evade this detector.\n\n"
            "The labels (`gold`, `severity`) ship in plaintext in "
            "`data/eval.jsonl`. This is an open reference benchmark, not a "
            "hidden-answer-key benchmark: the eval set can be fingerprinted "
            "from the published data, and third-party leaderboard submissions "
            "should be treated as self-reported."
        ),
        reproducibility_notes=(
            "Every row is a pure function of (generator version, domain, seed, "
            "index). Regenerate with `generate_suite(domain, seed, n_tasks)` "
            "from https://github.com/caiotheodoro/lossbench. The same seed "
            "yields byte-identical tasks: CI runs the pipeline twice per commit "
            "and fails on any diff outside runtime metadata. "
            "Because identity is code-version dependent, cite a revision rather "
            "than `main`."
        ),
        contact="https://github.com/caiotheodoro/lossbench/issues",
        source_revision=_source_revision(),
        results_table=results_table,
        coverage_note=coverage_note,
        severity_composition_table=render_card_composition_table(composition),
        honest_limits=_honest_limits(bool(generated_at)),
    )
    (out / "README.md").write_text(card, encoding="utf-8")

    # Redistribution governance is fail-closed and covers the complete staged
    # tree, including copied result artifacts and the generated manifest. The
    # scan is deliberately non-redacting: one secret-shaped or PII-shaped hit
    # aborts before the staging tree can replace the output or reach the Hub.
    governance = _load_artifact_governance()
    governance.validate_card_boundaries(card)
    manifest = governance.build_governance_manifest(
        out,
        eval_task_count=len(eval_tasks),
        train_task_count=len(train_tasks),
        eval_seed=EVAL_SEED,
        train_seed=TRAIN_SEED,
        result_run_id=runconfig.get("run_id") if generated_at else None,
    )
    (out / governance.MANIFEST_NAME).write_text(
        governance.manifest_json(manifest), encoding="utf-8"
    )
    serialized_manifest = strict_json_loads(
        (out / governance.MANIFEST_NAME).read_text(encoding="utf-8")
    )
    governance.validate_governance_manifest(serialized_manifest)
    findings = governance.scan_payload_tree(out)
    if findings:
        raise ValueError("artifact governance scan failed: " + governance.format_findings(findings))

    # eval.yaml is intentionally NOT emitted. The only manifest shape this repo
    # can currently produce (id/dataset/task_types/metric/license/paper) is the
    # exact shape HF rejects at push-time validation; the constraint and the
    # absence of the old specs file are recorded in packaging/hf/README.md.
    # The schema HF actually wants
    # (name/description/evaluation_framework/tasks[].id) needs `lossbench` added
    # to HF's `evaluation_framework` enum first, which is blocker B-3. Until B-3
    # clears we publish as a plain dataset with no eval.yaml rather than ship a
    # file that fails validation. Do not "fix" this by emitting the new schema
    # early -- the benchmark listing is still beta + allow-listed.
    return certificate


def _remove_path(path: Path) -> None:
    if path.is_symlink() or path.is_file():
        path.unlink()
    elif path.exists():
        shutil.rmtree(path)


def _replace_tree(staging: Path, out: Path) -> None:
    """Move a complete staged payload into place without deleting `out` early.

    POSIX cannot atomically replace a nonempty directory with another directory,
    so this uses a same-directory backup during the final two rename operations.
    Crucially, every validation, render and write has already succeeded before
    the existing output is touched; any failure while building leaves `out`
    byte-for-byte intact.
    """
    backup = out.parent / f".{out.name}.backup-{os.getpid()}-{uuid.uuid4().hex}"
    backup_active = False
    if out.exists() or out.is_symlink():
        os.rename(out, backup)
        backup_active = True
    try:
        os.rename(staging, out)
    except BaseException:
        if backup_active and backup.exists() and not out.exists():
            os.rename(backup, out)
        raise
    if backup_active and backup.exists():
        try:
            _remove_path(backup)
        except OSError:
            # The new payload is already installed; a stale hidden backup is
            # preferable to reporting failure after a successful replacement.
            pass


def build_payload(
    out: Path,
    per_domain: int,
    artifacts: Path,
    run_dir: Path | None = None,
) -> dict:
    """Build in a temporary sibling and replace `out` only on success."""
    out = Path(out)
    # Keep even parent-directory creation after cheap input/metadata preflight;
    # the implementation revalidates immediately before rendering in case the
    # artifact tree changed underneath the caller.
    validate_size_override(per_domain, artifacts, run_dir)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging = Path(tempfile.mkdtemp(prefix=f".{out.name}.build-{os.getpid()}-", dir=out.parent))
    # mkdtemp is private-by-default; the payload root keeps ordinary directory
    # permissions once moved into place.
    staging.chmod(0o755)
    try:
        certificate = _build_payload_into(staging, per_domain, artifacts, run_dir=run_dir)
    except BaseException:
        _remove_path(staging)
        raise
    try:
        _replace_tree(staging, out)
    except BaseException:
        if staging.exists():
            _remove_path(staging)
        raise
    return certificate


def _positive_int(value: str) -> int:
    parsed = int(value)
    if parsed < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return parsed


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", default=DEFAULT_REPO)
    parser.add_argument("--per-domain", type=_positive_int, default=EVAL_PER_DOMAIN)
    parser.add_argument("--artifacts", type=Path, default=_REPO_ROOT / "artifacts")
    parser.add_argument(
        "--run-dir",
        type=Path,
        default=None,
        help=(
            "explicit run directory whose leaderboard.json the card renders; "
            "default: auto-discover the most recent complete real-inference "
            "run under --artifacts"
        ),
    )
    parser.add_argument("--out", type=Path, default=Path("/tmp/lossbench-hf"))
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="build the payload locally and stop before touching the Hub",
    )
    args = parser.parse_args()

    try:
        validate_size_override(args.per_domain, args.artifacts, args.run_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    try:
        certificate = build_payload(args.out, args.per_domain, args.artifacts, run_dir=args.run_dir)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))

    print(f"payload built in {args.out}")
    for path in sorted(args.out.rglob("*")):
        if path.is_file():
            print(f"  {path.relative_to(args.out)}  {path.stat().st_size:,} bytes")
    print(f"  contamination: overlap={certificate['signature_overlap']} valid=True")

    if args.dry_run:
        print("dry run: nothing uploaded")
        return

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(args.repo, repo_type="dataset", exist_ok=True)
    api.upload_folder(
        repo_id=args.repo,
        repo_type="dataset",
        folder_path=str(args.out),
        commit_message=(
            f"finance-v1: {certificate['eval_tasks']} eval / "
            f"{certificate['train_tasks']} train, overlap 0.0"
        ),
    )
    print(f"published https://huggingface.co/datasets/{args.repo}")


if __name__ == "__main__":
    main()
