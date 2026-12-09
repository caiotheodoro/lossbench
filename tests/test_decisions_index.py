"""Decision-index generation gate."""

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_decisions_index_check():
    result = subprocess.run(
        [sys.executable, "scripts/decisions_index.py", "--check"],
        cwd=ROOT,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_index_preserves_file_order_and_marks_anomalies():
    text = (ROOT / "docs/DECISIONS-INDEX.md").read_text()
    assert "File order is preserved exactly" in " ".join(text.split())
    d001 = text.index("| 1 | D001 |")
    d002 = text.index("| 2 | D002 |")
    assert d001 < d002
    assert "Date-order anomaly" in text
