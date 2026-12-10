"""Dataset composition artifact and dataset-card disclosure tests."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "derived-artifacts/dataset-composition-finance-v1/dataset_composition.json"
RENDERED = ROOT / "derived-artifacts/dataset-composition-finance-v1/dataset_composition.md"


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


def test_dataset_composition_exact_counts_and_caveat():
    doc = _artifact()
    assert doc["schema"] == "lossbench.dataset-composition.v1"
    assert "suite exposure only" in doc["status"]
    assert "zero CRITICAL errors" in doc["critical_caveat"]
    assert doc["critical_outcome_evidence"]["unexercised_by_all_replayed_model_arms"] is True
    assert set(doc["critical_outcome_evidence"]["critical_errors_by_arm"]) == {
        "phi-4-mini-instruct-q4_k_m",
        "qwen2.5-7b-instruct-q4_k_m",
    }
    splits = {split["split"]: split for split in doc["splits"]}
    assert set(splits) == {"eval", "train"}
    eval_split = splits["eval"]
    train_split = splits["train"]
    assert eval_split["seed"] == 7
    assert eval_split["n_tasks"] == 3000
    assert train_split["seed"] == 101
    assert train_split["n_tasks"] == 1500
    keys = ("LOW", "MEDIUM", "HIGH", "CRITICAL", "total")
    assert {key: eval_split["totals"][key] for key in keys} == {
        "LOW": 947,
        "MEDIUM": 871,
        "HIGH": 873,
        "CRITICAL": 309,
        "total": 3000,
    }
    rows = {row["domain"]: row for row in eval_split["rows"]}
    assert rows["reconciliation"]["CRITICAL"] == 0
    assert rows["payment_repair"]["CRITICAL"] == 130
    assert rows["settlement"]["CRITICAL"] == 179
    assert eval_split["totals"]["critical_share"] == pytest.approx(309 / 3000)


def test_dataset_composition_artifact_regenerates_byte_exactly(tmp_path: Path):
    out = tmp_path / "composition"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/dataset_composition.py"), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out / "dataset_composition.json").read_bytes() == ARTIFACT.read_bytes()
    assert (out / "dataset_composition.md").read_bytes() == RENDERED.read_bytes()


def test_published_card_contains_domain_by_severity_composition(tmp_path: Path):
    publish_path = ROOT / "packaging/hf/publish.py"
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "lossbench_hf_publish_for_composition", publish_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)

    out = tmp_path / "payload"
    module.build_payload(out, per_domain=5, artifacts=tmp_path / "empty-artifacts")
    card = (out / "README.md").read_text(encoding="utf-8")
    assert "## Severity composition" in card
    assert "### eval split (seed 7)" in card
    assert "### train split (seed 101)" in card
    assert "| domain | LOW | MEDIUM | HIGH | CRITICAL | total | CRITICAL share |" in card
    assert "**CRITICAL exercise caveat.**" in card
    assert "priced-in-theory but unexercised" in card
    assert "`escalate_cost` field is exactly `c_human`" in card
    assert "false-positive review" in card
