import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from scripts.make_readme_figure import load, table  # noqa: E402


def test_readme_results_table_is_generated_from_the_annex():
    _doc, rows = load()
    readme = (REPO / "README.md").read_text(encoding="utf-8")
    assert table(rows) in readme


def test_every_readme_number_is_bound_or_declared():
    from scripts.check_readme_numbers import check

    assert check() == []
