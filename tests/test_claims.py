"""docs/CLAIMS.md must not point at evidence that is not there."""

from __future__ import annotations

import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CLAIMS = ROOT / "docs" / "CLAIMS.md"
STATUSES = {"measured", "control only", "unmeasured"}


def _rows() -> list[dict[str, str]]:
    rows = []
    for line in CLAIMS.read_text(encoding="utf-8").splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[HC]\d+", cells[0]):
            rows.append(dict(zip(("id", "claim", "status", "evidence"), cells, strict=True)))
    return rows


def test_claims_table_parses_and_uses_known_statuses():
    rows = _rows()
    assert {r["id"] for r in rows} >= {"H0", "H1", "C1", "C2", "C3", "C4", "C5"}
    assert len({r["id"] for r in rows}) == len(rows)
    for row in rows:
        assert row["status"] in STATUSES, row


def test_every_evidenced_claim_points_at_files_that_exist():
    for row in _rows():
        paths = re.findall(r"`([^`]+)`", row["evidence"])
        if row["status"] == "unmeasured":
            assert not paths, f"{row['id']} is unmeasured but cites {paths}"
            continue
        assert paths, f"{row['id']} is {row['status']} but cites no evidence path"
        for pattern in paths:
            assert list(ROOT.glob(pattern)), f"{row['id']}: nothing matches {pattern}"


def _model_artifacts() -> list[Path]:
    """Committed run directories that came from real inference."""
    return [
        p.parent
        for p in ROOT.glob("artifacts/*/leaderboard.json")
        if json.loads(p.read_text()).get("runner") == "openai_compat"
    ]


def _h1_model_verdicts() -> list[dict]:
    """H1 blocks that test at least one pair of language-model arms."""
    blocks = []
    for run_dir in _model_artifacts():
        intervals = run_dir / "intervals.json"
        if not intervals.exists():
            continue
        if json.loads((run_dir / "leaderboard.json").read_text()).get("partial"):
            continue  # a budget-aborted run is not a result
        h1 = json.loads(intervals.read_text()).get("h1") or {}
        tested = h1.get("n_supported", 0) + h1.get("n_not_observed", 0)
        if h1.get("evidence") == "model" and h1.get("status") == "tested" and tested > 0:
            blocks.append(h1)
    return blocks


def test_model_claims_are_not_marked_measured_on_a_stub_artifact():
    """Model-level rows may only be `measured` once a committed artifact
    comes from real inference."""
    if _model_artifacts():
        return
    by_id = {r["id"]: r for r in _rows()}
    for claim_id in ("H1", "C6", "C7"):
        assert by_id[claim_id]["status"] == "unmeasured", by_id[claim_id]


def test_h1_is_measured_only_by_a_model_verdict():
    """H1 needs more than a real-inference artifact: its intervals.json must
    hold an H1 block whose evidence is "model" and in which at least one pair
    reached a verdict (supported or not observed). A run where every pair is
    gated out, a partial (budget-aborted) run, a stub run and the
    trained-local control all leave it unmeasured."""
    h1 = next(r for r in _rows() if r["id"] == "H1")
    if not _h1_model_verdicts():
        assert h1["status"] == "unmeasured", h1


def test_positive_control_results_cannot_be_cited_for_h1():
    """Everything under experiments/h1_control/results is a control: it says
    so in a banner, its H1 block is never "model" evidence, and neither the
    H1 row nor any model row may cite it."""
    results = sorted((ROOT / "experiments" / "h1_control" / "results").glob("*.json"))
    for path in results:
        doc = json.loads(path.read_text())
        if path.name.endswith(".effort.json"):
            continue
        assert "NOT MODEL EVIDENCE" in doc["banner"], path.name
        if "h1" in doc:
            assert doc["h1"]["evidence"] == "positive_control", path.name
    for row in _rows():
        if "experiments/h1_control" in row["evidence"]:
            assert row["status"] == "control only", row
            assert row["id"] not in ("H1", "C6", "C7"), row


def test_docs_do_not_assert_the_unmeasured_hypothesis():
    paper = (ROOT / "docs" / "paper" / "lossbench-draft.md").read_text(encoding="utf-8")
    assert "We show" not in paper
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "results-v0.1.0" not in readme
