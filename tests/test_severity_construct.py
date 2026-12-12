"""Severity-construct evidence and adversarial mutation gates."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from copy import deepcopy
from pathlib import Path

import pytest

from lossbench.generate.prompt import PROMPT_VERSION_ENV
from lossbench.metrics.severity_construct import (
    CANONICAL_COMPLETIONS_SHA256,
    EXPOSURE_ALIGNED_SENSITIVITY,
    FROZEN_V1_SEVERITY,
    StoredCompletionError,
    analyze_stored_completions,
    canonical_tasks,
    computed_exposure_class,
    effective_severity,
    sha256_text,
    verify_analysis_document,
)
from lossbench.schema import Severity
from lossbench.util.canonical import canonical_json

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = ROOT / "derived-artifacts/severity-construct-seed7/severity_construct.json"
RENDERED = ROOT / "derived-artifacts/severity-construct-seed7/severity_construct.md"


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


def test_canonical_severity_construct_artifact_exact_claims() -> None:
    doc = _artifact()
    mismatch = doc["settlement_mismatch"]
    assert mismatch["n_tasks"] == 1000
    assert mismatch["review_threshold_crossing_mismatch_count"] == 349
    assert mismatch["strict_scalar_mismatch_count"] == 503
    rows = {
        (r["signal"], r["task_severity"], r["computed_exposure_class"]): r for r in mismatch["rows"]
    }
    assert rows[("COUNTERPARTY_MISMATCH", "HIGH", "LOW")]["count"] == 167
    assert rows[("DELAYED", "MEDIUM", "HIGH")]["count"] == 87
    assert rows[("MISSING_CONFIRMATION", "MEDIUM", "HIGH")]["count"] == 95
    assert rows[("DELAYED", "MEDIUM", "LOW")]["crosses_high_review_threshold"] is False
    assert rows[("MISSING_CONFIRMATION", "MEDIUM", "LOW")]["crosses_high_review_threshold"] is False

    pair = doc["pair_sensitivity"]["semantics"]
    frozen_recon = pair[FROZEN_V1_SEVERITY]["reconciliation"]
    aligned_recon = pair[EXPOSURE_ALIGNED_SENSITIVITY]["reconciliation"]
    aligned_risk = pair[EXPOSURE_ALIGNED_SENSITIVITY]["principal_risk"]
    assert frozen_recon["loss_diff"] == pytest.approx(574.6)
    assert frozen_recon["loss_diff_ci"] == pytest.approx([193.79, 951.625])
    assert aligned_recon["loss_diff"] == pytest.approx(-797.8)
    assert aligned_recon["loss_diff_ci"] == pytest.approx([-1106.0, -493.985])
    assert aligned_risk["loss_diff"] == pytest.approx(-83789.0)
    assert aligned_risk["loss_diff_ci"] == pytest.approx([-114779.025, -53766.975])
    assert aligned_recon["rank_disagreement_share"] == 1.0
    assert aligned_risk["rank_disagreement_share"] == 1.0
    assert aligned_recon["error_rate_diff"] == pytest.approx(0.042333333333333334)
    assert aligned_recon["error_rate_diff_ci"] == pytest.approx(
        [0.024333333333333332, 0.06000833333333321]
    )

    provenance = doc["provenance"]
    assert provenance["suite_seed"] == 7
    assert provenance["n_resamples"] == 10000
    assert provenance["bootstrap_seed"] == 20260828
    assert provenance["completion_rows_sha256"] == CANONICAL_COMPLETIONS_SHA256
    assert (
        provenance["task_manifest_sha256"]
        == "3b4dd40ae1ec1fe08ebb2758b72ac538e81a028759e9557de15ab212084f4760"
    )
    assert (
        provenance["task_order_sha256"]
        == "ebeae800d9b5bc5095242355855a1eb906f4d334694f06e5bc175e854746668e"
    )
    assert doc["frozen_h1"]["verdict"] == "not_observed"
    assert "not confirmatory H1 evidence" in doc["analysis_type"]
    assert "not evidence that H1 is true" in doc["interpretation"]["not_h1_support"]


def test_severity_construct_artifact_regenerates_byte_exactly(tmp_path: Path) -> None:
    out = tmp_path / "construct"
    subprocess.run(
        [sys.executable, str(ROOT / "scripts/severity_construct_analysis.py"), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, PROMPT_VERSION_ENV: "2"},
    )
    assert (out / "severity_construct.json").read_bytes() == ARTIFACT.read_bytes()
    assert (out / "severity_construct.md").read_bytes() == RENDERED.read_bytes()


def _toy_tasks_and_rows():
    tasks = canonical_tasks(n_tasks_per_domain=2)
    rows = []
    for arm in ("arm-a", "arm-b"):
        for task in tasks:
            rows.append(
                {
                    "arm": arm,
                    "task_id": task.id,
                    "text": json.dumps(task.gold),
                    "seed": 1,
                    "step": 0,
                    "error": None,
                }
            )
    return tasks, rows


def _toy_document(tasks, rows):
    return analyze_stored_completions(
        tasks,
        rows,
        completions_sha256=sha256_text(canonical_json(rows)),
        arm_a="arm-a",
        arm_b="arm-b",
        n_resamples=32,
        frozen_h1_verdict="not_observed",
        frozen_h1_verdict_reason="toy fixture",
        module_sha256="toy-module-hash",
    )


def test_toy_analysis_verifies_exactly() -> None:
    tasks, rows = _toy_tasks_and_rows()
    doc = _toy_document(tasks, rows)
    verify_analysis_document(
        doc,
        tasks,
        rows,
        completions_sha256=sha256_text(canonical_json(rows)),
    )


def test_selective_exclusion_fails_closed() -> None:
    tasks, rows = _toy_tasks_and_rows()
    with pytest.raises(StoredCompletionError, match="missing 1"):
        analyze_stored_completions(
            tasks,
            rows[:-1],
            completions_sha256="mutated",
            arm_a="arm-a",
            arm_b="arm-b",
            n_resamples=8,
            module_sha256="toy-module-hash",
        )


def test_row_reordering_fails_closed() -> None:
    tasks, rows = _toy_tasks_and_rows()
    mutated = deepcopy(rows)
    mutated[0], mutated[1] = mutated[1], mutated[0]
    with pytest.raises(StoredCompletionError, match="completion order differs"):
        analyze_stored_completions(
            tasks,
            mutated,
            completions_sha256="mutated",
            arm_a="arm-a",
            arm_b="arm-b",
            n_resamples=8,
            module_sha256="toy-module-hash",
        )


def test_outcome_flipping_is_detected_by_verification() -> None:
    tasks, rows = _toy_tasks_and_rows()
    doc = _toy_document(tasks, rows)
    mutated = deepcopy(rows)
    mutated[0]["text"] = json.dumps({"verdict": "__flipped__"})
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_analysis_document(
            doc,
            tasks,
            mutated,
            completions_sha256=sha256_text(canonical_json(rows)),
        )


def test_row_supplied_label_substitution_is_detected_not_trusted() -> None:
    tasks, rows = _toy_tasks_and_rows()
    doc = _toy_document(tasks, rows)
    mutated = deepcopy(rows)
    settlement_index = next(
        i for i, row in enumerate(mutated) if row["task_id"].startswith("settlement:")
    )
    mutated[settlement_index]["severity"] = "LOW"
    mutated[settlement_index]["exposure_class"] = "LOW"
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_analysis_document(
            doc,
            tasks,
            mutated,
            completions_sha256=sha256_text(canonical_json(rows)),
        )


def test_hidden_task_severity_substitution_is_detected() -> None:
    tasks, rows = _toy_tasks_and_rows()
    doc = _toy_document(tasks, rows)
    mutated_tasks = list(tasks)
    index = next(i for i, task in enumerate(mutated_tasks) if task.domain == "settlement")
    original = mutated_tasks[index].severity
    replacement = Severity.CRITICAL if original != Severity.CRITICAL else Severity.LOW
    mutated_tasks[index] = mutated_tasks[index].model_copy(update={"severity": replacement})
    with pytest.raises(ValueError, match="does not reproduce"):
        verify_analysis_document(
            doc,
            mutated_tasks,
            rows,
            completions_sha256=sha256_text(canonical_json(rows)),
        )


def test_exposure_alignment_reads_state_not_substituted_gold() -> None:
    tasks, _rows = _toy_tasks_and_rows()
    settlement = next(task for task in tasks if task.domain == "settlement")
    exposure = computed_exposure_class(settlement)
    corrupted = settlement.model_copy(deep=True)
    corrupted.gold["exposure_class"] = "CRITICAL" if exposure != "CRITICAL" else "LOW"
    assert computed_exposure_class(corrupted) == exposure
    assert effective_severity(corrupted, EXPOSURE_ALIGNED_SENSITIVITY) == Severity(exposure)


def test_unknown_severity_semantics_rejected() -> None:
    tasks, _rows = _toy_tasks_and_rows()
    with pytest.raises(ValueError, match="unknown severity semantics"):
        effective_severity(tasks[0], "quietly_substitute_labels")
