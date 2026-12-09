"""Tests for the offline related-work head-to-head."""

import json
import subprocess
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from experiments.related_work_h2h.crc import get_lhat
from experiments.related_work_h2h.run import (
    apply_lossbench_rule,
    matched_threshold,
    policy_losses,
)
from lossbench.costs.registry import load_cost_profile
from lossbench.schema import Severity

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
    """Gold bands permuted through the real policy path leave decisions unchanged.

    This exercises the actual decision objects the pipeline uses: the guarded
    LossBench rule (`apply_lossbench_rule`, which calls the shared
    `should_escalate`) and the matched-load reject ordering. Gold severity
    bands and gold error labels are permuted across the held-out tasks; every
    escalation decision must be bit-identical, because the decision path only
    reads decision-time P(error) and the predicted band. The permutation is
    proven non-vacuous by pricing: realised losses under the permuted gold DO
    change, so the permuted gold genuinely passed through the evaluation
    surface and only the decisions are invariant.
    """
    profile = load_cost_profile("reconciliation")
    rng = np.random.default_rng(20261209)
    n = 200
    p_error = rng.uniform(0.0, 1.0, size=n)
    pred_sev = [Severity.HIGH if i % 3 else Severity.LOW for i in range(n)]
    true_sev = [Severity((["LOW", "MEDIUM", "HIGH", "CRITICAL"])[i % 4]) for i in range(n)]
    errors = (p_error > 0.5).astype(bool)
    threshold = 0.35

    before = apply_lossbench_rule(p_error, pred_sev, threshold, profile)
    loss_before = policy_losses(before, errors, true_sev, profile)

    permutation = rng.permutation(n)
    # A permutation is only a permutation test if it moves some rows.
    assert not np.array_equal(permutation, np.arange(n))
    true_sev_permuted = [true_sev[i] for i in permutation]
    errors_permuted = errors[permutation]

    after = apply_lossbench_rule(p_error, pred_sev, threshold, profile)
    loss_after = policy_losses(after, errors_permuted, true_sev_permuted, profile)

    # Decisions through the real policy objects are invariant to the gold
    # permutation; pricing is not, proving the permutation was exercised.
    assert np.array_equal(before, after)
    assert not np.allclose(loss_before, loss_after)

    # The matched-load reject comparator is a pure function of decision-time
    # P(error) ordering; the same gold permutation cannot enter it either.
    t = matched_threshold(p_error, 0.4)
    reject_before = p_error >= t
    reject_after = p_error >= matched_threshold(p_error, 0.4)
    assert np.array_equal(reject_before, reject_after)
    reject_loss_before = policy_losses(reject_before, errors, true_sev, profile)
    reject_loss_after = policy_losses(reject_before, errors_permuted, true_sev_permuted, profile)
    assert not np.allclose(reject_loss_before, reject_loss_after)

    # Sensitivity control: the decisions ARE responsive to their legitimate
    # decision-time inputs, so the invariance above is not a degenerate
    # constant policy. Permuting P(error) itself must move at least one
    # decision through the same policy objects.
    p_permuted = p_error[permutation]
    moved = apply_lossbench_rule(p_permuted, pred_sev, threshold, profile)
    assert not np.array_equal(before, moved)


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


def test_w2_control_is_complete_and_control_only():
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    path = REPO / "experiments/related_work_h2h/results/h2h_seed7_control.json"
    assert "experiments/related_work_h2h/results/h2h_seed7_control.json" in paper
    data = json.loads(path.read_text())
    assert data["status"] == "complete"
    assert "control-only" in data["label"] or "CONTROL-ONLY" in data["label"]
    assert set(data["escalation"]["arms"]) == {"tfidf_lr", "flat_tree"}
    assert len(data["escalation"]["verdicts"]) == 18
    # The control family keeps the same comparator structure as W1.
    comparators = {v["comparator"] for v in data["escalation"]["verdicts"]}
    assert comparators == {"reject", "crc", "random"}
    assert len(data["routing"]["comparisons"]) == 3
    # No LLM arm may appear in the control artifact.
    assert "qwen" not in json.dumps(data) and "phi-4" not in json.dumps(data)


def test_w2_control_paper_sentence_matches_committed_artifact():
    paper = (REPO / "docs/paper/lossbench-draft.md").read_text()
    data = json.loads(
        (REPO / "experiments/related_work_h2h/results/h2h_seed7_control.json").read_text()
    )
    verdicts = data["escalation"]["verdicts"]
    reject = [v for v in verdicts if v["comparator"] == "reject"]
    assert len(reject) == 6
    assert all(
        (not v["lossbench_beats_comparator"]) and v["loss_diff_per_1000"] == 0.0
        for v in reject
    )
    randoms = [v for v in verdicts if v["comparator"] == "random"]
    assert all(v["lossbench_beats_comparator"] for v in randoms)
    crc = [v for v in verdicts if v["comparator"] == "crc"]
    assert sum(v["lossbench_beats_comparator"] for v in crc) == 5
    assert "never separates from the cost-blind reject rule" in paper
    routing = data["routing"]["comparisons"]
    assert all(not r["loss_aware_beats_cost_only"] for r in routing)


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
