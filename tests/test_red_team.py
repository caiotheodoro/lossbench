"""Red-team document structure: one dated disposition per CLAIMS row."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs/RED-TEAM.md").read_text()
CLAIMS = (ROOT / "docs/CLAIMS.md").read_text()
DISPOSITIONS = {"withstood", "narrowed", "residual", "not_verified", "falsified"}


def _claim_ids() -> set[str]:
    ids = set()
    for line in CLAIMS.splitlines():
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 4 and re.fullmatch(r"[HC]\d+", cells[0]):
            ids.add(cells[0])
    return ids


def _red_team_rows() -> list[dict[str, str]]:
    rows = []
    for line in TEXT.splitlines():
        if not line.startswith("|") or line.startswith(("| Claim ID", "|---")):
            continue
        cells = [c.strip() for c in line.strip().strip("|").split("|")]
        if len(cells) == 5 and re.fullmatch(r"[HC]\d+", cells[0]):
            keys = ("id", "attack", "date", "disposition", "evidence")
            rows.append(dict(zip(keys, cells, strict=True)))
    return rows


def test_every_claim_has_exactly_one_red_team_disposition_row():
    rows = _red_team_rows()
    assert {r["id"] for r in rows} == _claim_ids()
    assert len(rows) == len(_claim_ids())


def test_every_red_team_row_uses_fixed_vocabulary_and_dated_evidence():
    for row in _red_team_rows():
        assert row["disposition"] in DISPOSITIONS, row
        assert re.fullmatch(r"20\d\d-\d\d-\d\d", row["date"]), row
        assert len(row["attack"]) >= 20, row
        assert "`" in row["evidence"], row
        evidence_words = ("pytest", "artifact", "reproduces", "remains")
        assert any(word in row["evidence"] for word in evidence_words), row


def test_red_team_covers_named_december_concerns():
    assert "#6" in TEXT
    assert "#12" in TEXT
    assert "#13" in TEXT
    assert "NOT_VERIFIED-here" in TEXT


def test_red_team_is_not_presented_as_full_suite():
    assert "not replacements for it" in TEXT
