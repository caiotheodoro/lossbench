"""Exact-head checks for the zero-inference terminal HSR v1.3 artifact."""

from __future__ import annotations

import json
import subprocess
import sys
from fractions import Fraction
from math import comb
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts/hsr_v13_terminal_power.py"
ARTIFACT_DIR = ROOT / "derived-artifacts/hsr-v13-terminal"
ARTIFACT_JSON = ARTIFACT_DIR / "terminal_power.json"
ARTIFACT_MD = ARTIFACT_DIR / "terminal_power.md"

sys.path.insert(0, str(ROOT / "scripts"))

import hsr_v13_terminal_power as terminal  # noqa: E402


def _artifact() -> dict:
    return json.loads(ARTIFACT_JSON.read_text())


def test_consensus_latest_oracle_equivalence_bound_is_derived_from_design_counts() -> None:
    derivation = terminal.consensus_latest_derivation()
    assert len(terminal.ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES) == 10
    assert len(set(terminal.ZERO_OR_ONE_VALID_AMENDMENT_FAMILIES)) == 10
    assert derivation["zero_or_one_valid_amendment_families"]["rows"] == 150
    assert derivation["ordered_amount_chain"]["oracle_equivalent_rows"] == 15
    assert derivation["mixed_amount_date_chain"]["oracle_equivalent_rows"] == 0
    assert derivation["oracle_equivalent_rows_lower_bound"] == 165
    assert derivation["correct_rows_lower_bound"] == 165
    assert (
        derivation["consensus_preservation"]["minimum_correct_identical_witnesses_after_one_fault"]
        >= derivation["consensus_preservation"]["minimum_identical_payloads_for_consensus"]
    )


def test_threshold_algebra_and_terminal_decision_exact() -> None:
    doc = terminal.build_document()
    threshold = doc["threshold_result"]
    assert threshold["cmax_lower_bound"] == 165
    assert threshold["T_lower_bound"] == max(126, 165 + 18) == 183
    assert threshold["evaluation_rows"] == 180
    assert threshold["T_minus_evaluation_rows_at_lower_bound"] == 3
    assert doc["terminal_decision"] == {
        "terminal_label": "STOP_UNDERPOWERED_BEFORE_INFERENCE",
        "positive_separation_possible": False,
        "inference_prohibited": True,
        "basis": [
            "Cmax >= 165",
            "T = max(126, Cmax + 18) >= 183",
            "180 rows are the census maximum, so T > 180 makes positive separation impossible",
            (
                "even the charitable T=168 stress case has exact marginal planning power "
                "below 0.50 at p=0.90"
            ),
        ],
    }


def test_charitable_t168_binomial_power_matches_independent_exact_fraction() -> None:
    n = 180
    threshold = 168
    independent = sum(Fraction(comb(n, k) * (9**k), 10**n) for k in range(threshold, n + 1))
    power = terminal.exact_binomial_tail_decimal(n, threshold, 9, 10)
    assert power["rational_numerator"] == str(independent.numerator)
    assert power["rational_denominator"] == str(independent.denominator)
    assert power["decimal_exact_or_high_precision"].startswith("0.080414860652834605544256966")
    assert float(power["decimal_17_significant_digits"]) < 0.5

    doc_power = _artifact()["charitable_power_check"]["binomial_planning_power_at_p_0_90"]
    assert doc_power == power
    assert _artifact()["charitable_power_check"]["T"] == 168
    assert _artifact()["charitable_power_check"]["owner_power_rule_evaluation"]["result"] == (
        "STOP_UNDERPOWERED_BEFORE_INFERENCE"
    )


def test_committed_terminal_artifacts_regenerate_byte_exactly(tmp_path: Path) -> None:
    out = tmp_path / "terminal"
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(out)],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )
    assert (out / "terminal_power.json").read_bytes() == ARTIFACT_JSON.read_bytes()
    assert (out / "terminal_power.md").read_bytes() == ARTIFACT_MD.read_bytes()
    subprocess.run(
        [sys.executable, str(SCRIPT), "--out", str(ARTIFACT_DIR), "--check"],
        cwd=ROOT,
        check=True,
        capture_output=True,
        text=True,
    )


def test_terminal_markdown_carries_citations_caveats_and_nonclaims() -> None:
    text = ARTIFACT_MD.read_text()
    assert "STOP_UNDERPOWERED_BEFORE_INFERENCE" in text
    assert "Cmax >= 165" in text
    assert "= 183 > 180" in text
    assert "about **0.08**" in text
    assert "docs/HSR-MICRO-V1.md" in text
    assert "amended-v13-critique.md" in text
    assert "not represented as an" in text
    assert "exhaustive correctness audit" in text
    assert "no model capability conclusion follows" in text
    assert "no model incapacity conclusion follows" in text
    assert (ROOT / "docs/HSR-MICRO-V1.md").is_file()
    assert (
        ROOT
        / "experiments/hsr_micro_v1/validation/model_hsr_micro_v1_qwen15_r45_corrective"
        / "validation_report.json"
    ).is_file()
