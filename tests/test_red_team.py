"""Red-team document structure; rows are evidence pointers, not decorations."""

import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs/RED-TEAM.md").read_text()


def test_every_red_team_row_has_a_command_and_result_cell():
    lines = [line for line in TEXT.splitlines() if line.startswith("|")]
    rows = [line for line in lines if not line.startswith(("| Attack", "|---"))]
    assert len(rows) >= 5
    for row in rows:
        cells = [c.strip() for c in row.strip("|").split("|")]
        assert len(cells) == 4
        assert re.search(r"`[^`]+`", cells[2]), row
        assert cells[3], row


def test_red_team_is_not_presented_as_full_suite():
    assert "not replacements for it" in TEXT
    assert "pending" in TEXT or "passed" in TEXT or "failed" in TEXT
