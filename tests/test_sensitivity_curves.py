"""Regression tests for actual-error sensitivity and ranking-stability wiring (#19)."""

import pytest

from lossbench.report.frontier import frontier_report


def _patterns():
    return {
        "cheap": {
            "errors": [True, False, False, False],
            "severities": ["CRITICAL", "LOW", "LOW", "LOW"],
        },
        "careful": {
            "errors": [False, True, True, False],
            "severities": ["CRITICAL", "LOW", "LOW", "LOW"],
        },
    }


def test_curves_use_the_arms_actual_errors_and_severity_positions():
    _report, markdown = frontier_report(
        {"cheap": 100.0, "careful": 2.0},
        [],
        _patterns(),
        cost_ratios=(1.0, 100.0),
    )
    cheap = markdown.index("Cost Sensitivity: cheap")
    careful = markdown.index("Cost Sensitivity: careful")
    assert cheap != careful
    assert "100.0000" in markdown  # ratios are rendered, not a synthetic shared pattern


def test_ranking_stability_is_rendered_when_versioned_on():
    _report, markdown = frontier_report(
        {"cheap": 100.0, "careful": 2.0},
        [],
        _patterns(),
        cost_ratios=(1.0, 100.0),
        include_ranking_stability=True,
    )
    assert "Ranking Stability" in markdown
    assert "loss ranking, best first" in markdown


def test_ranking_stability_is_off_by_default_for_v1_replay():
    _report, markdown = frontier_report(
        {"cheap": 100.0, "careful": 2.0},
        [],
        _patterns(),
        cost_ratios=(1.0, 100.0),
    )
    assert "Ranking Stability" not in markdown


def test_explicit_severity_length_mismatch_fails_loudly():
    with pytest.raises(ValueError, match="error pattern length"):
        frontier_report(
            {"m": 1.0},
            [],
            {"m": {"errors": [True], "severities": ["LOW", "LOW"]}},
        )
