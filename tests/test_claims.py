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


def test_model_claims_are_not_marked_measured_on_a_stub_artifact():
    """H1 and model-level rows may only be `measured` once a committed
    artifact comes from real inference."""
    runners = {
        json.loads(p.read_text())["runner"] for p in ROOT.glob("artifacts/*/leaderboard.json")
    }
    if "openai_compat" in runners:
        return
    by_id = {r["id"]: r for r in _rows()}
    for claim_id in ("H1", "C6", "C7"):
        assert by_id[claim_id]["status"] == "unmeasured", by_id[claim_id]


def test_docs_do_not_assert_the_unmeasured_hypothesis():
    paper = (ROOT / "docs" / "paper" / "lossbench-draft.md").read_text(encoding="utf-8")
    assert "We show" not in paper
    readme = (ROOT / "README.md").read_text(encoding="utf-8")
    assert "results-v0.1.0" not in readme
