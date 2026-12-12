"""Publication-infrastructure gates for package metadata and the HF payload."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import string
import sys
import tomllib
from pathlib import Path

import pytest
import yaml

from lossbench.generate import generate_suite
from lossbench.schema import Task

_REPO_ROOT = Path(__file__).resolve().parents[1]
_EXPORTER_PATH = _REPO_ROOT / "packaging" / "hf" / "exporter.py"
_PUBLISH_PATH = _REPO_ROOT / "packaging" / "hf" / "publish.py"
_TEST_REVISION = "483bb2b28f0f1cbefff1fbc218d7c542ec82764c"


def _load_module(path: Path, name: str):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


exporter = _load_module(_EXPORTER_PATH, "lossbench_pubinfra_exporter")
publish = _load_module(_PUBLISH_PATH, "lossbench_pubinfra_publish")


def _card() -> str:
    return exporter.build_dataset_card(
        benchmark_id="LossBench finance-v1",
        description="Synthetic expected-loss finance benchmark",
        license_name="cc-by-4.0",
        task_count=4500,
        domains=["reconciliation", "payment_repair", "settlement"],
        severity_taxonomy=["LOW", "MEDIUM", "HIGH", "CRITICAL"],
        cost_model_ids=["flat", "reconciliation", "principal_risk", "review_heavy"],
        contamination_policy="Exact and bounded near-duplicate measurements; not semantic proof.",
        reproducibility_notes="Regenerate from pinned source and seeds.",
        contact="https://github.com/caiotheodoro/lossbench/issues",
        source_revision=_TEST_REVISION,
    )


def _python_block(card: str) -> str:
    match = re.search(r"```python\n(.*?)\n```", card, re.DOTALL)
    assert match is not None
    return match.group(1)


def test_package_metadata_is_complete_and_consistent():
    project = tomllib.loads((_REPO_ROOT / "pyproject.toml").read_text())["project"]
    assert project["version"] == "0.1.0"
    assert project["readme"] == "README.md"
    assert project["license"] == "Apache-2.0"
    assert project["license-files"] == ["LICENSE"]
    assert project["authors"]
    assert project["maintainers"]
    assert "License :: OSI Approved :: Apache Software License" in project["classifiers"]
    assert project["urls"]["Repository"] == "https://github.com/caiotheodoro/lossbench"
    assert "PyPI" not in project["urls"]

    citation = yaml.safe_load((_REPO_ROOT / "CITATION.cff").read_text())
    assert citation["cff-version"] == "1.2.0"
    assert citation["type"] == "software"
    assert citation["version"] == project["version"]
    assert citation["license"] == "Apache-2.0"
    assert citation["repository-code"] == project["urls"]["Repository"]
    assert "date-released" not in citation
    assert "doi" not in citation

    contributing = (_REPO_ROOT / "CONTRIBUTING.md").read_text()
    assert "make validate" in contributing
    assert "must not upload to PyPI or Hugging Face" in contributing


def test_card_yaml_and_complete_required_sections():
    card = _card()
    assert card.startswith("---\n")
    metadata = yaml.safe_load(card.split("---\n", 2)[1])
    assert metadata["license"] == "cc-by-4.0"
    assert metadata["configs"][0]["default"] is True
    assert {x["split"] for x in metadata["configs"][0]["data_files"]} == {"eval", "train"}

    for heading in (
        "## Overview",
        "## Quick Start",
        "## Tasks",
        "## Row format",
        "### Top-level row fields",
        "### Nested `initial_state` shapes",
        "### Nested `gold` shapes",
        "## Curation and annotation",
        "## Bias and limitations",
        "## License",
        "## Use boundaries",
        "## Severity taxonomy",
        "## Severity composition",
        "## Cost models",
        "## Results",
        "## Coverage",
        "## Contamination policy",
        "## Reproducibility",
        "## Contact",
    ):
        assert heading in card
    numbered = re.findall(r"^\d+\. \*\*", card, flags=re.MULTILINE)
    assert len(numbered) >= 8


def test_quick_start_python_parses_and_uses_serialized_row_contract():
    card = _card()
    assert 'load_dataset("caiotheodoro/lossbench-finance-v1")' in card
    assert f"git+https://github.com/caiotheodoro/lossbench.git@{_TEST_REVISION}" in card
    assert "pip install lossbench`; it installs" in card

    code = _python_block(card)
    tree = ast.parse(code)
    subscripted_fields = {
        node.slice.value
        for node in ast.walk(tree)
        if isinstance(node, ast.Subscript)
        and isinstance(node.value, ast.Name)
        and node.value.id == "row"
        and isinstance(node.slice, ast.Constant)
    }
    assert {
        "initial_state",
        "gold",
        "available_tools",
        "severity",
        "difficulty",
        "seed",
        "domain",
        "id",
    } <= subscripted_fields
    for expected in (
        'isinstance(row["initial_state"], dict)',
        'isinstance(row["gold"], dict)',
        'isinstance(row["available_tools"], list)',
        'isinstance(row["severity"], str)',
        'isinstance(row["difficulty"], float)',
        'isinstance(row["seed"], int)',
    ):
        assert expected in code
    assert "json.loads" not in code

    # The type claims are the exporter's real types, not merely prose: validate
    # a canonical serialized row against every isinstance assertion above.
    task = generate_suite("reconciliation", seed=7, n_tasks=1)[0]
    row = json.loads(task.model_dump_json(exclude={"signature"}))
    assert isinstance(row["initial_state"], dict)
    assert isinstance(row["gold"], dict)
    assert isinstance(row["available_tools"], list)
    assert isinstance(row["severity"], str)
    assert isinstance(row["difficulty"], float)
    assert isinstance(row["seed"], int)


def test_every_exported_top_level_field_is_documented():
    card = _card()
    top_section = card.split("### Top-level row fields", 1)[1].split(
        "### Nested `initial_state` shapes", 1
    )[0]
    documented = set(re.findall(r"^\| `([a-z_]+)` \|", top_section, flags=re.MULTILINE))
    exported = set(Task.model_fields) - {"signature"}
    assert documented == exported
    assert "`signature` is deliberately absent" in card


def test_nested_structure_tables_cover_domain_objects_and_variant_types():
    card = _card()
    for fragment in (
        "reconciliation `initial_state.ledger`",
        "reconciliation `initial_state.statement` | object or null",
        "reconciliation `initial_state.prior_bookings` | optional list of strings",
        "payment_repair `initial_state.payment`",
        "payment_repair `initial_state.exception_signal.detail`",
        "integer `risk_score`",
        "float `match_score`",
        "settlement `initial_state.trade`",
        "settlement `initial_state.settlement_signal.detail`",
        "boolean `confirmation_received`",
        "payment_repair `gold` | object with string `verdict`, string `exception_type`, "
        "boolean `repair_safe`",
        "`exception_type` as string or null",
    ):
        assert fragment in card


def test_no_fabricated_index_tag_or_live_publication_claims():
    card = _card()
    forbidden = (
        "available on PyPI",
        "published to PyPI",
        "has been uploaded",
        "live dataset has been republished",
        "`v0.1.0`",
        "release tag `v",
        "pip install lossbench\n",
    )
    for phrase in forbidden:
        assert phrase not in card
    assert "does not assert that a" in card
    assert "does not perform a\npackage-index or release-tag upload" in card


def test_template_substitution_is_strict(monkeypatch, tmp_path):
    broken = tmp_path / "broken-template.md"
    broken.write_text("missing: $not_supplied\n", encoding="utf-8")
    monkeypatch.setattr(exporter, "_TEMPLATE_PATH", broken)
    with pytest.raises(KeyError):
        _card()

    template = string.Template(
        (_REPO_ROOT / "packaging/hf/dataset_card_template.md").read_text(encoding="utf-8")
    )
    with pytest.raises(KeyError):
        template.substitute(benchmark_id="x")


def test_metric_definitions_contract_additions_are_present():
    text = (_REPO_ROOT / "metrics/definitions.md").read_text(encoding="utf-8")
    for fragment in (
        "## Severity-weighted operational loss",
        "realized operational loss is `0`",
        "## pass@1, pass@k, and pass^k",
        "best-of-k",
        "all-of-k reliability",
        "## Expected calibration error provenance",
        "Missing confidence is not zero confidence",
        "## Contamination measurement contract",
        "does not establish\nsemantic decontamination",
        "## Token cost is not operational loss",
        "lossbench-run-regime-v1",
        "retry-assisted rows presented as pass@1",
    ):
        assert fragment in text


def test_publication_document_validation_and_payload_staging(tmp_path):
    publish._validate_publication_documents()
    out = tmp_path / "payload"
    out.mkdir()
    publish._stage_publication_documents(out)
    for relative in ("CHANGELOG.md", "CITATION.cff", "CONTRIBUTING.md", "metrics/definitions.md"):
        assert (out / relative).read_bytes() == (_REPO_ROOT / relative).read_bytes()


def test_publication_document_validation_fails_closed(monkeypatch, tmp_path):
    monkeypatch.setattr(publish._IMPL, "_REPO_ROOT", tmp_path)
    with pytest.raises(ValueError, match="pyproject.toml"):
        publish._validate_publication_documents()


def test_generated_card_preserves_privacy_and_use_boundaries():
    card = _card()
    publish._load_artifact_governance().validate_card_boundaries(card)
    canonical = " ".join(card.split())
    for fragment in (
        "synthetic seeded fixtures",
        "not payment instructions",
        "preserve human override",
        "autonomous execution loop",
        "scanned for secret-shaped",
        "not a proof that every possible form of personal data is absent",
    ):
        assert " ".join(fragment.split()) in canonical
