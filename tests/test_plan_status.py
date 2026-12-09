"""Plan-status honesty gates."""

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
TEXT = (ROOT / "docs/PLAN-STATUS.md").read_text()


def test_plan_status_names_open_external_and_baseline_gaps():
    assert "At least five model baselines | open" in TEXT
    assert "HF dataset, leaderboard, and interactive Space live | open" in TEXT
    assert "External model or agent evaluated by another party | open" in TEXT
    assert "Benchmark cited or integrated by a model/harness project | open" in TEXT
    assert "Finance operator or fintech team testing control plane | open" in TEXT


def test_plan_status_names_finance_v2_and_human_label_triggers():
    assert "Finance-v2 registered measurement | blocked" in TEXT
    assert "signed pre-registration tag" in TEXT
    assert "Human or expert labels | blocked" in TEXT
    assert "qualified labelers" in TEXT


def test_plan_status_does_not_claim_routing_result_before_artifact():
    assert "open pending related-work head-to-head integration" in TEXT
    assert "must not be fabricated" in TEXT
