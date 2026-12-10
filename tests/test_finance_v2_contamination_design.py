"""Pin the finance-v2 prefreeze contamination design surface (D058/D059).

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


def _bound_row(bound: str) -> str:
    prefix = f"| {bound} |"
    rows = [
        line.strip()
        for line in DOC.read_text(encoding="utf-8").splitlines()
        if line.strip().startswith(prefix)
    ]
    assert len(rows) == 1
    return rows[0]


def test_design_document_exists_and_is_marked_prefreeze():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "prefreeze pre-registered design surface" in text
    assert "D058" in text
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


def test_b5_entity_disjointness_acceptance_value_is_exact():
    assert _bound_row("B5") == (
        "| B5 | Entity-vocabulary disjointness by construction (§3.1) | "
        "zero shared entity surface forms across the train/eval partition, "
        "per domain |"
    )


def test_b6_template_disjointness_acceptance_value_is_exact():
    assert _bound_row("B6") == (
        "| B6 | Template-family disjointness by construction (§3.2) | "
        "zero shared template families across the train/eval partition, "
        "per domain |"
    )


def test_partition_construction_is_exact_and_role_independent():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "keyed BLAKE2s-256 digest" in text
    assert "`lossbench-financev2-partition-v1`" in text
    assert "The suite role (`train` or `eval`) is not an input at any point." in text
    assert "the output role is likewise never an input" in text
    assert "compare the two digest bytes exactly" in text
    assert "If the digests are equal, the build fails closed" in text
    assert "the lower keyed digest is assigned to train" in text
    assert "the higher keyed digest is assigned to eval" in text
    assert "surface form plus the suite role" not in text


def test_verdict_categories_and_inconclusive_floor_are_registered():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert "PASS / FAIL / INCONCLUSIVE" in text
    assert "INCONCLUSIVE" in text
    assert "0.9 of probes" in text
    assert "never be silently read as decontamination" in text


def test_disjoint_entity_design_invariants_are_registered():
    text = _squash(DOC.read_text(encoding="utf-8"))
    assert (
        "at least 40 distinct surface forms per entity type per partition per domain"
        in text
    )
    assert "train partition and an eval partition" in text
    assert "Held-out template families" in text
    assert "Reference-namespace disjointness" in text
    # Shared realistic distributions are explicitly not partitioned.
    assert "Amounts, currencies, value dates" in text
    assert "are **not** partitioned" in text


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


def test_d058_entry_exists_and_is_prefreeze_bounded():
    text = _squash(DECISIONS.read_text(encoding="utf-8"))
    assert "D058 (2026-12-10)" in text
    assert "before any finance-v2 suite generation" in text
    assert "implements nothing" in text
    assert "post hoc and is not authorized" in text


def test_d059_correction_entry_is_append_only_and_no_implementation():
    text = _squash(DECISIONS.read_text(encoding="utf-8"))
    assert "D059 (2026-12-10)" in text
    assert "pre-integration correction" in text
    assert "It implements nothing and measures nothing" in text
    assert "Frozen evidence and stored completions are unchanged" in text
    assert "D058 remains append-only history" in text
    assert "zero-sharing acceptance values" in text
