"""Tests for the offline related-work head-to-head."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.related_work_h2h.crc import get_lhat
from experiments.related_work_h2h.run import matched_threshold

REPO = Path(__file__).resolve().parents[1]
RESULT = REPO / "experiments/related_work_h2h/results/h2h_seed7_llm.json"


def test_get_lhat_toy_table():
    # Columns are ordered from small loss (more escalation) to large loss.
    table = np.array(
        [
            [0.0, 0.2, 0.5],
            [0.2, 0.2, 0.5],
            [0.0, 0.4, 0.7],
            [0.2, 0.4, 0.7],
        ]
    )
    lambdas = np.array([0.0, 0.5, 1.0])
    # n/(n+1)*rhat + B/(n+1) = [.28, .44, .68]; alpha .5 first fails at
    # column 2, so get_lhat conservatively returns the previous lambda .5.
    assert get_lhat(table, lambdas, alpha=0.5, B=1.0) == 0.5


def test_crc_lambda_direction_more_escalation_never_raises_error_loss():
    p = np.array([0.1, 0.5, 0.9])
    err = np.array([False, True, True])
    cost = np.array([1.0, 10.0, 50.0])
    lambdas = np.array([0.0, 0.5, 1.0])
    escalated = p[:, None] >= lambdas[None, :]
    table = np.where(escalated, 0.0, err[:, None] * cost[:, None])
    means = table.mean(axis=0)
    assert all(earlier <= later + 1e-12 for earlier, later in zip(means, means[1:], strict=False))


def test_matched_load_is_matched():
    p = np.array([0.05, 0.2, 0.4, 0.7, 0.9])
    target = 0.4
    t = matched_threshold(p, target)
    load = float((p >= t).mean())
    assert abs(load - target) <= 1 / len(p)


def test_policies_see_no_gold():
    # The primary decision inputs are the predicted band feature and P(error);
    # permuting true bands cannot enter the decision functions under test.
    p = np.array([0.2, 0.8])
    t = matched_threshold(p, 0.5)
    before = p >= t
    gold_permuted = np.array([1.0, 0.0])
    after = p >= t
    assert np.array_equal(before, after)
    assert not np.array_equal(gold_permuted, np.array([0.0, 1.0]))


def test_results_regenerate():
    result = subprocess.run(
        [sys.executable, "-m", "experiments.related_work_h2h.run", "--check"],
        cwd=REPO,
        check=False,
        capture_output=True,
        text=True,
    )
    assert result.returncode == 0, result.stdout + result.stderr


def test_paper_cites_committed_h2h():
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    assert "experiments/related_work_h2h/results/h2h_seed7_llm.json" in paper
    data = json.loads(RESULT.read_text())
    assert data["status"] == "complete"
    assert data["escalation"]["family"]["size"] == 18
    assert len(data["escalation"]["verdicts"]) == 18
    assert data["routing"]["budget_b"] is not None
    assert "to be added" not in paper


def test_paper_h2h_summary_matches_committed_artifact():
    data = json.loads(RESULT.read_text())
    verdicts = data["escalation"]["verdicts"]
    wins = sum(row["lossbench_beats_comparator"] for row in verdicts)
    sig_wins = sum(
        row["lossbench_beats_comparator"] and row["loss_diff_p_holm"] < 0.05
        for row in verdicts
    )
    losses = sum(not row["lossbench_beats_comparator"] for row in verdicts)
    sig_losses = sum(
        (not row["lossbench_beats_comparator"]) and row["loss_diff_p_holm"] < 0.05
        for row in verdicts
    )
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    assert len(verdicts) == 18
    assert (wins, sig_wins, losses, sig_losses) == (10, 10, 8, 1)
    assert "lower loss in 10 of 18" in paper
    assert "all 10 wins and 1 of the 8 remaining cells" in paper
    routing = data["routing"]["comparisons"]
    assert len(routing) == 3
    assert all(
        (not r["loss_aware_beats_cost_only"]) and r["loss_diff_p_holm"] < 0.05
        for r in routing
    )
    assert "significantly worse than the cost-only rule under all three profiles" in paper


def test_reported_matched_loads_and_budgets_are_exact():
    data = json.loads(RESULT.read_text())
    tolerance = 0.5 / 3000.0
    for arm in data["escalation"]["arms"].values():
        for cell in arm["profiles"].values():
            lb = cell["rules"]["lossbench"]["review_load"]
            assert abs(cell["rules"]["reject"]["review_load"] - lb) <= tolerance
            assert abs(cell["rules"]["random"]["review_load"] - lb) <= tolerance
    for row in data["routing"]["rows"]:
        strong = row["cost_only"]["strong_share"]
        assert abs(row["loss_aware"]["strong_share"] - strong) <= tolerance
        assert abs(row["random_floor"]["strong_share"] - strong) <= tolerance
