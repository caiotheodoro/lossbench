"""The trained-local positive control runs through the real harness and can
never be read as model evidence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # experiments/ is not installed

from experiments.h1_control import null_sim, run  # noqa: E402
from experiments.h1_control.effort import EffortLog  # noqa: E402
from lossbench.eval.harness import EvalHarness  # noqa: E402
from lossbench.generate import generate_suite  # noqa: E402
from lossbench.metrics.h1 import EVIDENCE_CONTROL  # noqa: E402


@pytest.fixture(scope="module")
def smoke():
    effort = EffortLog()
    return run.run(40, 30, effort), effort


def test_control_is_bannered_and_is_not_model_evidence(smoke):
    doc, _ = smoke
    assert doc["banner"] == "TRAINED-LOCAL POSITIVE CONTROL — NOT MODEL EVIDENCE"
    assert doc["h1"]["evidence"] == EVIDENCE_CONTROL
    assert doc["h1"]["eligible_classes"] == ["trained_local"]
    assert doc["frozen_config"] is False  # 40/30 is not the frozen size
    classes = {arm: row["class"] for arm, row in doc["leaderboard"].items()}
    assert classes["tfidf_lr"] == classes["flat_tree"] == "trained_local"
    assert classes["rule_oracle"] == "reference"


def test_control_arms_go_through_the_harness_and_carry_p_error(smoke):
    doc, _ = smoke
    board = doc["leaderboard"]
    assert board["rule_oracle"]["pass_at_1"] == 1.0
    assert board["blind_enumerator"]["pass_at_1"] == board["modal_constant"]["pass_at_1"]
    for arm in ("tfidf_lr", "flat_tree"):
        assert board[arm]["parse_rate"] == 1.0
        assert board["modal_constant"]["pass_at_1"] < board[arm]["pass_at_1"] < 1.0
    # only the two trained arms form an H1 pair; every reference pair is ineligible
    tested = [p for p in doc["h1"]["pairs"] if p["verdict"] != "ineligible"]
    assert [(p["arm_a"], p["arm_b"]) for p in tested] == [("tfidf_lr", "flat_tree")]


def test_trained_runner_states_confidence_and_harness_stores_p_error():
    tasks = generate_suite("settlement", seed=101, n_tasks=40)
    make_model, featurize = run.ARM_SPECS["flat_tree"]
    model = make_model().fit(
        featurize([t.prompt for t in tasks]), [json.dumps(t.gold, sort_keys=True) for t in tasks]
    )
    runner = run.TrainedLocalRunner("flat_tree", model, featurize)
    task = generate_suite("settlement", seed=7, n_tasks=1)[0]
    stated = json.loads(runner.decide(task.prompt).text)["confidence"]
    event = EvalHarness(runner).run_task(task).events[-1]
    assert event.calibrated_probability == pytest.approx(1.0 - stated)
    assert event.observed_outcome["severity"] == task.severity.value


def test_control_is_deterministic(smoke):
    doc, _ = smoke
    again = run.run(40, 30, EffortLog())
    assert json.dumps(again, sort_keys=True) == json.dumps(doc, sort_keys=True)


def test_control_plane_compares_the_fitted_threshold_with_four_comparators(smoke):
    doc, _ = smoke
    plane = doc["control_plane"]
    assert plane["n_comparisons"] == len(plane["comparisons"]) == 2 * 4 * 2 * 4
    assert {r["comparator"] for r in plane["comparisons"]} == {
        "never_escalate",
        "always_escalate",
        "no_estimate",
        "permuted_p_error",
    }
    for row in plane["comparisons"]:
        assert 0.0 <= row["fitted_threshold"] <= 1.0
        assert row["loss_diff"] == pytest.approx(
            row["fitted_policy_loss"] - row["comparator_loss"], abs=1e-3
        )
        assert row["loss_diff_p_holm"] >= row["loss_diff_p"]
        if row["better_than_comparator"]:
            assert row["loss_diff"] < 0 and row["loss_diff_p_holm"] < 0.05


def test_effort_log_records_observed_stages(smoke):
    _, effort = smoke
    summary = effort.summary()
    assert summary["provenance"].startswith("observed")
    assert summary["model_calls"] == 0 and summary["external_cost_usd"] == 0.0
    names = [s["stage"] for s in summary["stages"]]
    assert "train:tfidf_lr" in names and "h1_bootstrap" in names
    assert all(s["wall_s"] >= 0 and s["cpu_s"] >= 0 for s in summary["stages"])
    assert summary["peak_rss_mb"] > 0


def test_wilson_interval():
    lo, hi = null_sim.wilson(0, 300)
    assert lo == pytest.approx(0.0, abs=1e-12) and hi == pytest.approx(0.0126, abs=1e-3)
    lo, hi = null_sim.wilson(15, 300)
    assert lo < 0.05 < hi


# D007: the CRITICAL-tail null scenarios ----------------------------------------

RESULTS = Path(__file__).resolve().parent.parent / "experiments" / "h1_control" / "results"


def test_in_the_tail_scenarios_no_flip_is_true():
    """Arm A is more accurate AND cheaper in expectation under both H1
    profiles, so every `supported` there is false. With no CRITICAL error
    observed for B, B looks cheaper under principal_risk: the trap."""
    from lossbench.costs.registry import load_cost_profile
    from lossbench.metrics.h1 import H1_PROFILES

    for lam in null_sim.TAIL_LAMBDAS.values():
        a = dict(null_sim.TAIL_COUNTS_A)
        b = {**null_sim.TAIL_COUNTS_B, "CRITICAL": lam}
        assert sum(a.values()) < sum(b.values())
        for pid in H1_PROFILES:
            cost = load_cost_profile(pid).severity_costs
            loss_a = sum(cost[s] * n for s, n in a.items())
            loss_b = sum(cost[s] * n for s, n in b.items())
            assert loss_a < loss_b, (pid, lam)
        risk = load_cost_profile("principal_risk").severity_costs
        seen_b = sum(risk[s] * n for s, n in null_sim.TAIL_COUNTS_B.items())
        assert seen_b < sum(risk[s] * n for s, n in a.items())


def test_committed_null_simulation_covers_the_tail_and_the_guard_closes_it():
    doc = json.loads((RESULTS / "null_sim_n3000_draws2000.json").read_text())
    rows = {row["scenario"]: row for row in doc["scenarios"]}
    assert list(rows) == list(null_sim.SCENARIOS)
    assert doc["passes_5pct"] is True
    for row in rows.values():
        assert row["cross_check_mismatches"] == 0 and row["cross_checked_against_h1_report"] > 0
        assert row["false_supported_new_rule_wilson95"][1] <= 0.05
        assert row["false_supported_new_rule"] <= row["false_supported_without_tail_guard"]
    for scenario in null_sim.TAIL_LAMBDAS:
        row = rows[scenario]
        # without the guard the D004 criterion fails; this is the defect
        assert row["false_supported_without_tail_guard_wilson95"][1] > 0.05
        assert row["draws_with_a_flip_cell_new_rule"]["principal_risk"] == 0
