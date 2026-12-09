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


def test_number_scanner_does_not_hide_ordered_list_or_html_prose(tmp_path):
    from scripts.check_readme_numbers import prose_occurrences

    sample = tmp_path / "README.md"
    sample.write_text(
        "1. The ordered item still costs 42 in prose.\n"
        "<p data-width=\"720\"><strong>HTML prose still costs 43.</strong></p>\n",
        encoding="utf-8",
    )
    occurrences = prose_occurrences(sample)
    assert [item["number"] for item in occurrences] == ["42", "43"]
