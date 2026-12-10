"""Pin the finance-v2 prefreeze contamination design surface (D054).

This test gates documentation only. The design surface is pre-registered
before any finance-v2 generation, freeze, or outcome; it implements and
measures nothing.
"""

from __future__ import annotations

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOC = ROOT / "docs" / "FINANCE-V2-CONTAMINATION-DESIGN.md"
DECISIONS = ROOT / "docs" / "DECISIONS.md"


def _squash(text: str) -> str:
    return re.sub(r"\s+", " ", text)


def test_design_document_exists_and_is_marked_prefreeze():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "prefreeze pre-registered design surface" in text
    assert "D054" in text
    assert "not a freeze" in text
    assert "not a generator implementation" in text
    assert "not a contamination verdict" in text


def test_registered_bounds_are_present_with_exact_values():
    text = _squash(DOC.read_text(encoding="utf-8"))
    # B1/B2 exact overlaps are hard-zero.
    assert "Exact input-signature overlap" in text
    assert "Answer-inclusive signature overlap" in text
    # B3: near-duplicate rate ceiling at the unchanged instrument threshold.
    assert "≤ 0.01 aggregate" in text
    assert "threshold 0.8" in text
    # B4: worst-row bound.
    assert "< 0.9" in text
    # Instrument identity is pinned to the unchanged v1 method.
    assert "lossbench-input-state-minhash-v1" in text


def test_verdict_categories_and_inconclusive_floor_are_registered():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "PASS / FAIL / INCONCLUSIVE" in text
    assert "INCONCLUSIVE" in text
    assert "0.9 of probes" in text
    assert "never be silently read as decontamination" in text


def test_disjoint_entity_design_invariants_are_registered():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "at least 40" in text
    assert "train partition" in text and "eval partition" in text
    assert "held-out" in text or "template families" in text
    assert "Reference-namespace disjointness" in text or "reference namespaces" in text
    # Shared realistic distributions are explicitly not partitioned.
    assert "not" in text and "partitioned" in text
    assert "Amounts, currencies, value dates" in text


def test_motivation_is_cited_from_the_committed_finance_v1_artifact_only():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "contamination-minhash-shipped-seed7" in text
    assert "near_duplicate_eval_rows" in text
    assert "231 of 3,000 eval rows" in text
    assert "0.8828125" in text


def test_no_finance_v2_outcome_or_verdict_is_claimed():
    text = _squash(DOC.read_text(encoding="utf-8")).lower()
    assert "no finance-v2 evaluation rows exist" in text
    # The document must not assert that finance-v2 passes anything.
    assert "finance-v2 passes" not in text
    assert "finance-v2 is decontaminated" not in text


def test_d054_entry_exists_and_is_prefreeze_bounded():
    text = _squash(DECISIONS.read_text(encoding="utf-8"))
    assert "D054 (2026-12-10)" in text
    assert "before any finance-v2 suite generation" in text
    assert "implements nothing" in text
    assert "post hoc and is not authorized" in text
