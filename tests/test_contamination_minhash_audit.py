"""Committed MinHash contamination audit gates."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = (
    ROOT
    / "derived-artifacts/contamination-minhash-shipped-seed7/contamination_minhash.json"
)
SCRIPT = ROOT / "scripts/contamination_minhash_audit.py"


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


def test_minhash_audit_exact_claims() -> None:
    doc = _artifact()
    assert doc["schema_version"] == "lossbench.contamination-minhash-audit/v1"
    method = doc["method"]
    assert method["shingle_width"] == 5
    assert method["permutations"] == 128
    assert method["threshold"] == 0.8
    assert method["seed"] == 11
    assert "prompt, gold and metadata excluded" in method["document"]

    pair = doc["canonical_pair"]
    assert pair["train_seed"] == 101
    assert pair["eval_seed"] == 7
    assert pair["train_tasks_per_domain"] == 500
    assert pair["eval_tasks_per_domain"] == 1000
    assert pair["train_tasks"] == 1500
    assert pair["eval_tasks"] == 3000
    assert pair["train_domain_counts"] == {
        "reconciliation": 500,
        "payment_repair": 500,
        "settlement": 500,
    }
    assert pair["eval_domain_counts"] == {
        "reconciliation": 1000,
        "payment_repair": 1000,
        "settlement": 1000,
    }
    assert all(
        len(value) == 64
        for key, value in pair["input_hashes"].items()
        if key.endswith("sha256")
    )

    measurement = pair["measurement"]
    assert measurement["train_rows"] == 1500
    assert measurement["eval_rows"] == 3000
    assert measurement["near_duplicate_eval_rows"] == 231
    assert measurement["near_duplicate_eval_rate"] == 231 / 3000
    assert measurement["max_nearest_similarity"] == 0.8828125
    histogram = measurement["nearest_similarity_histogram"]
    assert sum(bin_["count"] for bin_ in histogram) == 3000
    assert histogram[8]["count"] == 231
    assert histogram[9]["count"] == 0

    controls = doc["controls"]
    assert controls["false_fire"]["rate"] == 0.0
    detections = {row["name"]: row for row in controls["perturbed_leak_detection"]}
    assert detections["exact_input_copy"]["measured_detection"]["rate"] == 1.0
    assert detections["numeric_jitter"]["measured_detection"]["rate"] == 1.0
    assert detections["partial_paraphrase"]["measured_detection"]["rate"] == 0.0
    assert detections["combined_paraphrase_numeric_jitter"]["measured_detection"]["rate"] == 0.0
    assert "not semantic decontamination" in doc["interpretation"]["what_is_not_measured"]


def test_minhash_audit_regenerates_byte_exactly(tmp_path: Path) -> None:
    out = tmp_path / "audit"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert (out / "contamination_minhash.json").read_bytes() == ARTIFACT.read_bytes()


def test_minhash_audit_check_mode_passes() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert "regenerates byte-identically" in completed.stdout
