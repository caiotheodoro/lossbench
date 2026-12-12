"""Committed gold-independent contamination audit gates."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from lossbench.generate.prompt import PROMPT_VERSION_ENV

ROOT = Path(__file__).resolve().parents[1]
ARTIFACT = (
    ROOT
    / "derived-artifacts/contamination-input-only-seed7/contamination_input_only.json"
)
SCRIPT = ROOT / "scripts/contamination_input_only_audit.py"


def _artifact() -> dict:
    return json.loads(ARTIFACT.read_text())


def test_input_only_audit_exact_claims() -> None:
    doc = _artifact()
    assert doc["schema_version"] == "lossbench.contamination-input-only-audit/v1"
    pair = doc["canonical_pair"]
    assert pair["train_seed"] == 101
    assert pair["eval_seed"] == 7
    assert pair["train_tasks"] == 600
    assert pair["eval_tasks"] == 3000
    assert pair["input_overlap"] == 0.0
    assert pair["input_clean"] == 1.0
    assert pair["historical_certificate_values"] == {
        "signature_overlap": 0.0,
        "content_overlap": 0.0,
        "template_twin_rate": 0.11633333333333333,
        "clean": 1.0,
    }
    assert doc["historical_compatibility"]["content_signature_still_includes_gold"] is True
    assert doc["historical_compatibility"]["old_certificates_are_not_rewritten_or_regraded"] is True

    controls = {row["name"]: row for row in doc["negative_controls"]}
    assert controls["verbatim_answer_present"]["measured"] == {
        "exact_detection": 1.0,
        "answer_inclusive_detection": 1.0,
        "input_detection": 1.0,
    }
    for name in ("altered_gold", "absent_gold_empty_mapping"):
        assert controls[name]["measured"] == {
            "exact_detection": 0.0,
            "answer_inclusive_detection": 0.0,
            "input_detection": 1.0,
        }
        assert controls[name]["measured_matches_expected"] is True
        assert controls[name]["historical_clean_meaning"] == 1.0
        assert controls[name]["input_clean"] == 0.0
        assert controls[name]["overlap_shares"]["input_share_of_eval"] == 0.005


def test_input_only_audit_regenerates_byte_exactly(tmp_path: Path) -> None:
    out = tmp_path / "audit"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, PROMPT_VERSION_ENV: "2"},
    )
    assert (out / "contamination_input_only.json").read_bytes() == ARTIFACT.read_bytes()


def test_input_only_audit_check_mode_passes() -> None:
    completed = subprocess.run(
        [sys.executable, str(SCRIPT), "--check"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
        env={**os.environ, PROMPT_VERSION_ENV: "2"},
    )
    assert "regenerates byte-identically" in completed.stdout
